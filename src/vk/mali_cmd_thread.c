/*
 * SPDX-License-Identifier: MIT
 *
 * Command recording on its own thread (mali_cmd_thread.h).
 *
 * A command buffer's vkCmd* calls are queued in its vk_cmd_queue by the
 * application's thread. At a kick the queued list moves, whole, into a
 * batch (two list links change: the batch's head takes the first and last
 * entries), and the batch goes at the end of the device's FIFO. The
 * recording thread takes the batches in order and replays each entry into
 * the driver's real functions. The application's thread never touches an
 * entry again once it is in a batch, and the thread never touches the
 * command buffer's queue head, so the two need no lock but the FIFO's.
 *
 * Entries and batches live in the command buffer's linear allocator, which
 * only the application's thread allocates from; they are freed together
 * when the command buffer is reset, begun again or freed, and every one of
 * those first waits for the thread (sync_all).
 */
#include "mali_cmd_thread.h"

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "util/list.h"
#include "util/log.h"
#include "util/os_time.h"
#include "util/ralloc.h"

#include "mali_vk.h"

__thread bool mali_cmd_thread_tls_direct;

/* How long the thread keeps looking for the next batch before it sleeps,
 * and how long vkEndCommandBuffer spins before it sleeps on the thread:
 * both waits are usually far shorter, and a futex wake costs more than the
 * spin. */
#define WORKER_SPIN_NS (60 * 1000)
#define SYNC_SPIN_NS (4 * 1000 * 1000)

struct mali_cmd_thread {
   /* dev->vk.dispatch_table before the wrappers went in. */
   struct vk_device_dispatch_table real;

   pthread_t thread;
   pthread_mutex_t lock;
   pthread_cond_t work; /* the thread sleeps on it */
   pthread_cond_t idle; /* sync_all sleeps on it */
   struct list_head batches;
   /* Batches put in and replayed, ever. Written under lock, read without
    * it by the spins (atomics). */
   uint64_t queued;
   uint64_t done;
   bool sleeping;
   unsigned sync_waiters;
   bool quit;
   /* MALISX2_CMD_THREAD_ONLY: the thread name whose command buffers are
    * queued; empty for every thread. */
   char only[16];
   /* MALISX2_CMD_THREAD_SYNC, a diagnostic: 1 waits for the thread after
    * every command (the recording happens at the same point of the
    * application's thread as without the queue, only on another thread),
    * 2 after every kick. 0 (the default) never waits but at the end. */
   int sync_mode;
};

/* Whether this thread's command buffers are queued: 0 not asked yet, 1 yes,
 * 2 no. A thread's name is read once. */
static __thread uint8_t tls_producer;

struct mali_cmd_batch {
   struct list_head link;
   VkCommandBuffer cb;
   struct list_head cmds;
};

/* malisx2's own commands, which vk.xml (and so vk_cmd_queue) does not know:
 * an entry with type VK_CMD_TYPE_COUNT, which no generated entry has. */
enum own_kind {
   OWN_INDEX_RANGE,
   OWN_DEPTH_CULL,
   OWN_DEPTH_CULL_BELOW,
};

struct own_entry {
   struct vk_cmd_queue_entry e;
   enum own_kind kind;
   uint32_t u[4];
   float f;
};

static inline void
cpu_relax(void)
{
#if defined(__aarch64__)
   __asm__ volatile("yield" ::: "memory");
#endif
}

static struct mali_cmd_thread *
dev_thread(struct vk_device *vk)
{
   return container_of(vk, struct mali_device, vk)->cmd_thread;
}

static struct mali_cmd_thread *
cb_thread(struct vk_command_buffer *cb)
{
   return dev_thread(cb->base.device);
}

const struct vk_device_dispatch_table *
mali_cmd_thread_real(VkCommandBuffer h)
{
   return &cb_thread(vk_command_buffer_from_handle(h))->real;
}

/* ---------------------------------------------------------------------- */
/* The recording thread                                                    */

static void
run_own(VkCommandBuffer cb, const struct own_entry *o)
{
   switch (o->kind) {
   case OWN_INDEX_RANGE:
      mali_v7_CmdSetIndexRangeMALISX2(cb, o->u[0], o->u[1], o->u[2], o->u[3]);
      break;
   case OWN_DEPTH_CULL:
      mali_v7_CmdSetDepthCullMALISX2(cb, o->u[0]);
      break;
   case OWN_DEPTH_CULL_BELOW:
      mali_v7_CmdSetDepthCullBelowMALISX2(cb, o->u[0], o->f);
      break;
   }
}

/* Each entry alone through vk_cmd_queue_execute, which walks a queue's
 * list and reads nothing else of it: the batch belongs to this thread, so
 * its entries can be moved one at a time onto a list of one. */
static void
run_batch(struct mali_cmd_thread *th, struct mali_cmd_batch *b)
{
   list_for_each_entry_safe(struct vk_cmd_queue_entry, e, &b->cmds, cmd_link) {
      list_del(&e->cmd_link);
      if (e->type == VK_CMD_TYPE_COUNT) {
         run_own(b->cb, (const struct own_entry *)e);
         continue;
      }
      struct vk_cmd_queue one;
      list_inithead(&one.cmds);
      list_addtail(&e->cmd_link, &one.cmds);
      vk_cmd_queue_execute(&one, b->cb, &th->real);
   }
}

static void *
worker_main(void *arg)
{
   struct mali_cmd_thread *th = arg;

   mali_cmd_thread_tls_direct = true;
   pthread_setname_np(pthread_self(), "malisx2-cmd");

   pthread_mutex_lock(&th->lock);
   for (;;) {
      if (list_is_empty(&th->batches)) {
         if (th->quit)
            break;
         const uint64_t seen = th->queued;
         pthread_mutex_unlock(&th->lock);
         const uint64_t until = os_time_get_nano() + WORKER_SPIN_NS;
         while (__atomic_load_n(&th->queued, __ATOMIC_ACQUIRE) == seen &&
                !__atomic_load_n(&th->quit, __ATOMIC_ACQUIRE) && os_time_get_nano() < until)
            cpu_relax();
         pthread_mutex_lock(&th->lock);
         if (list_is_empty(&th->batches) && !th->quit) {
            th->sleeping = true;
            pthread_cond_wait(&th->work, &th->lock);
            th->sleeping = false;
         }
         continue;
      }
      struct mali_cmd_batch *b = list_first_entry(&th->batches, struct mali_cmd_batch, link);
      list_del(&b->link);
      pthread_mutex_unlock(&th->lock);

      run_batch(th, b);
      /* Command memory is CPU-uncached (mali_cmd_buffer.c slab_alloc): the
       * GPU sees this thread's writes only once they have left its core's
       * write buffer. The release below orders them for the other CPUs
       * alone; the application's thread may submit the command buffer
       * right after, and on the A53 cluster of an S922X the GPU then read
       * stale descriptors (a render target off by a quarter of a row).
       * DSB SY waits until every write of this core has completed. */
#if defined(__aarch64__)
      __asm__ volatile("dsb sy" ::: "memory");
#endif

      pthread_mutex_lock(&th->lock);
      __atomic_store_n(&th->done, th->done + 1, __ATOMIC_RELEASE);
      if (th->sync_waiters)
         pthread_cond_broadcast(&th->idle);
   }
   pthread_mutex_unlock(&th->lock);
   return NULL;
}

/* ---------------------------------------------------------------------- */
/* The application's side                                                  */

void
mali_cmd_thread_kick(VkCommandBuffer h)
{
   struct vk_command_buffer *cb = vk_command_buffer_from_handle(h);
   struct mali_cmd_thread *th = cb_thread(cb);

   if (!cb->cmd_queue.ctx || list_is_empty(&cb->cmd_queue.cmds))
      return;
   struct mali_cmd_batch *b = linear_alloc_child(cb->cmd_queue.ctx, sizeof(*b));
   if (!b) {
      /* What is queued cannot be replayed: the command buffer is invalid. */
      list_inithead(&cb->cmd_queue.cmds);
      vk_command_buffer_set_error(cb, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   b->cb = h;
   list_replace(&cb->cmd_queue.cmds, &b->cmds);
   list_inithead(&cb->cmd_queue.cmds);

   pthread_mutex_lock(&th->lock);
   list_addtail(&b->link, &th->batches);
   __atomic_store_n(&th->queued, th->queued + 1, __ATOMIC_RELEASE);
   if (th->sleeping)
      pthread_cond_signal(&th->work);
   pthread_mutex_unlock(&th->lock);
}

/* Until every batch put in so far is replayed: a spin first, then a sleep.
 * The release store of done after a batch and the acquire load here (or the
 * mutex) make what the thread recorded visible to the caller. */
static void
sync_all(struct mali_cmd_thread *th)
{
   pthread_mutex_lock(&th->lock);
   const uint64_t target = th->queued;
   pthread_mutex_unlock(&th->lock);

   if (__atomic_load_n(&th->done, __ATOMIC_ACQUIRE) >= target)
      return;
   const uint64_t until = os_time_get_nano() + SYNC_SPIN_NS;
   while (__atomic_load_n(&th->done, __ATOMIC_ACQUIRE) < target) {
      if (os_time_get_nano() < until) {
         cpu_relax();
         continue;
      }
      pthread_mutex_lock(&th->lock);
      th->sync_waiters++;
      while (th->done < target)
         pthread_cond_wait(&th->idle, &th->lock);
      th->sync_waiters--;
      pthread_mutex_unlock(&th->lock);
      break;
   }
}

void
mali_cmd_thread_sync_cb(VkCommandBuffer h)
{
   mali_cmd_thread_kick(h);
   sync_all(cb_thread(vk_command_buffer_from_handle(h)));
}

void
mali_cmd_thread_after(VkCommandBuffer h, bool kick)
{
   const int mode = cb_thread(vk_command_buffer_from_handle(h))->sync_mode;
   if (mode == 1 || (kick && mode == 2))
      mali_cmd_thread_sync_cb(h);
   else if (kick)
      mali_cmd_thread_kick(h);
}

static void
queue_own(VkCommandBuffer h, enum own_kind kind, uint32_t a, uint32_t b, uint32_t c,
          uint32_t d, float f)
{
   struct vk_command_buffer *cb = vk_command_buffer_from_handle(h);
   if (vk_command_buffer_has_error(cb))
      return;
   struct own_entry *o = linear_alloc_child(cb->cmd_queue.ctx, sizeof(*o));
   if (!o) {
      vk_command_buffer_set_error(cb, VK_ERROR_OUT_OF_HOST_MEMORY);
      return;
   }
   o->e.type = VK_CMD_TYPE_COUNT;
   o->kind = kind;
   o->u[0] = a;
   o->u[1] = b;
   o->u[2] = c;
   o->u[3] = d;
   o->f = f;
   list_addtail(&o->e.cmd_link, &cb->cmd_queue.cmds);
}

static VKAPI_ATTR void VKAPI_CALL
th_CmdSetIndexRangeMALISX2(VkCommandBuffer cb, uint32_t firstIndex, uint32_t indexCount,
                           uint32_t minIndex, uint32_t maxIndex)
{
   if (mali_cmd_thread_direct() || !mali_cmd_thread_deferred(cb))
      mali_v7_CmdSetIndexRangeMALISX2(cb, firstIndex, indexCount, minIndex, maxIndex);
   else
      queue_own(cb, OWN_INDEX_RANGE, firstIndex, indexCount, minIndex, maxIndex, 0.0f);
}

static VKAPI_ATTR void VKAPI_CALL
th_CmdSetDepthCullMALISX2(VkCommandBuffer cb, uint32_t flags)
{
   if (mali_cmd_thread_direct() || !mali_cmd_thread_deferred(cb))
      mali_v7_CmdSetDepthCullMALISX2(cb, flags);
   else
      queue_own(cb, OWN_DEPTH_CULL, flags, 0, 0, 0, 0.0f);
}

static VKAPI_ATTR void VKAPI_CALL
th_CmdSetDepthCullBelowMALISX2(VkCommandBuffer cb, VkBool32 enable, float depth)
{
   if (mali_cmd_thread_direct() || !mali_cmd_thread_deferred(cb))
      mali_v7_CmdSetDepthCullBelowMALISX2(cb, enable, depth);
   else
      queue_own(cb, OWN_DEPTH_CULL_BELOW, enable, 0, 0, 0, depth);
}

PFN_vkVoidFunction
mali_cmd_thread_own_proc(struct vk_device *vk, const char *name, PFN_vkVoidFunction real)
{
   if (!real || !dev_thread(vk))
      return real;
   if (!strcmp(name, "vkCmdSetIndexRangeMALISX2"))
      return (PFN_vkVoidFunction)th_CmdSetIndexRangeMALISX2;
   if (!strcmp(name, "vkCmdSetDepthCullMALISX2"))
      return (PFN_vkVoidFunction)th_CmdSetDepthCullMALISX2;
   if (!strcmp(name, "vkCmdSetDepthCullBelowMALISX2"))
      return (PFN_vkVoidFunction)th_CmdSetDepthCullBelowMALISX2;
   return real;
}

/* ---------------------------------------------------------------------- */
/* Command buffer and pool lifetime                                        */

static bool
producer_thread(const struct mali_cmd_thread *th)
{
   if (!tls_producer) {
      char name[16] = "";
      pthread_getname_np(pthread_self(), name, sizeof(name));
      tls_producer = !th->only[0] || !strcmp(name, th->only) ? 1 : 2;
   }
   return tls_producer == 1;
}

static VKAPI_ATTR VkResult VKAPI_CALL
th_BeginCommandBuffer(VkCommandBuffer h, const VkCommandBufferBeginInfo *info)
{
   struct vk_command_buffer *cb = vk_command_buffer_from_handle(h);
   struct mali_cmd_thread *th = cb_thread(cb);

   /* Beginning again resets the command buffer and its queue's memory. */
   if (cb->cmd_queue.ctx)
      sync_all(th);
   VkResult result = th->real.BeginCommandBuffer(h, info);
   if (result == VK_SUCCESS && !cb->cmd_queue.ctx && producer_thread(th)) {
      vk_cmd_queue_init(&cb->cmd_queue);
      if (!cb->cmd_queue.ctx)
         result = VK_ERROR_OUT_OF_HOST_MEMORY;
   }
   return result;
}

static VKAPI_ATTR VkResult VKAPI_CALL
th_EndCommandBuffer(VkCommandBuffer h)
{
   struct mali_cmd_thread *th = cb_thread(vk_command_buffer_from_handle(h));

   if (mali_cmd_thread_deferred(h)) {
      mali_cmd_thread_kick(h);
      sync_all(th);
   }
   return th->real.EndCommandBuffer(h);
}

static VKAPI_ATTR VkResult VKAPI_CALL
th_ResetCommandBuffer(VkCommandBuffer h, VkCommandBufferResetFlags flags)
{
   struct mali_cmd_thread *th = cb_thread(vk_command_buffer_from_handle(h));

   if (mali_cmd_thread_deferred(h))
      sync_all(th);
   return th->real.ResetCommandBuffer(h, flags);
}

static VKAPI_ATTR void VKAPI_CALL
th_FreeCommandBuffers(VkDevice device, VkCommandPool pool, uint32_t count,
                      const VkCommandBuffer *cbs)
{
   struct mali_cmd_thread *th = dev_thread(vk_device_from_handle(device));

   sync_all(th);
   th->real.FreeCommandBuffers(device, pool, count, cbs);
}

static VKAPI_ATTR VkResult VKAPI_CALL
th_ResetCommandPool(VkDevice device, VkCommandPool pool, VkCommandPoolResetFlags flags)
{
   struct mali_cmd_thread *th = dev_thread(vk_device_from_handle(device));

   sync_all(th);
   return th->real.ResetCommandPool(device, pool, flags);
}

static VKAPI_ATTR void VKAPI_CALL
th_DestroyCommandPool(VkDevice device, VkCommandPool pool, const VkAllocationCallbacks *alloc)
{
   struct mali_cmd_thread *th = dev_thread(vk_device_from_handle(device));

   sync_all(th);
   th->real.DestroyCommandPool(device, pool, alloc);
}

static VKAPI_ATTR void VKAPI_CALL
th_TrimCommandPool(VkDevice device, VkCommandPool pool, VkCommandPoolTrimFlags flags)
{
   struct mali_cmd_thread *th = dev_thread(vk_device_from_handle(device));

   sync_all(th);
   th->real.TrimCommandPool(device, pool, flags);
}

/* ---------------------------------------------------------------------- */
/* Device                                                                  */

void
mali_cmd_thread_init(struct mali_device *dev)
{
   const char *env = getenv("MALISX2_CMD_THREAD");
   if (!env || !atoi(env))
      return;

   struct mali_cmd_thread *th = calloc(1, sizeof(*th));
   if (!th)
      return;
   th->real = dev->vk.dispatch_table;
   const char *sync = getenv("MALISX2_CMD_THREAD_SYNC");
   th->sync_mode = sync ? atoi(sync) : 0;
   const char *only = getenv("MALISX2_CMD_THREAD_ONLY");
   if (only)
      snprintf(th->only, sizeof(th->only), "%s", only);
   pthread_mutex_init(&th->lock, NULL);
   pthread_cond_init(&th->work, NULL);
   pthread_cond_init(&th->idle, NULL);
   list_inithead(&th->batches);
   if (pthread_create(&th->thread, NULL, worker_main, th)) {
      mesa_loge("malisx2: MALISX2_CMD_THREAD: the recording thread did not start");
      pthread_cond_destroy(&th->idle);
      pthread_cond_destroy(&th->work);
      pthread_mutex_destroy(&th->lock);
      free(th);
      return;
   }
   dev->cmd_thread = th;

   struct vk_device_dispatch_table *t = &dev->vk.dispatch_table;
   mali_cmd_thread_wrap(t);
   if (t->BeginCommandBuffer)
      t->BeginCommandBuffer = th_BeginCommandBuffer;
   if (t->EndCommandBuffer)
      t->EndCommandBuffer = th_EndCommandBuffer;
   if (t->ResetCommandBuffer)
      t->ResetCommandBuffer = th_ResetCommandBuffer;
   if (t->FreeCommandBuffers)
      t->FreeCommandBuffers = th_FreeCommandBuffers;
   if (t->ResetCommandPool)
      t->ResetCommandPool = th_ResetCommandPool;
   if (t->DestroyCommandPool)
      t->DestroyCommandPool = th_DestroyCommandPool;
   if (t->TrimCommandPool)
      t->TrimCommandPool = th_TrimCommandPool;
   mesa_logi("malisx2: command buffers recorded on their own thread (MALISX2_CMD_THREAD), "
             "for threads named \"%s\", sync %d", th->only[0] ? th->only : "(any)",
             th->sync_mode);
}

void
mali_cmd_thread_finish(struct mali_device *dev)
{
   struct mali_cmd_thread *th = dev->cmd_thread;
   if (!th)
      return;
   pthread_mutex_lock(&th->lock);
   __atomic_store_n(&th->quit, true, __ATOMIC_RELEASE);
   pthread_cond_signal(&th->work);
   pthread_mutex_unlock(&th->lock);
   pthread_join(th->thread, NULL);
   dev->vk.dispatch_table = th->real;
   pthread_cond_destroy(&th->idle);
   pthread_cond_destroy(&th->work);
   pthread_mutex_destroy(&th->lock);
   free(th);
   dev->cmd_thread = NULL;
}
