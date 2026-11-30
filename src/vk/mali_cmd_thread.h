/*
 * SPDX-License-Identifier: MIT
 *
 * Command recording on its own thread (MALISX2_CMD_THREAD=1).
 *
 * Building a command buffer on v7 is CPU work in the driver for every
 * command: descriptors, the job chain, the index range of each indexed
 * draw. An emulator records from the thread that also emulates the GPU, so
 * that work adds to the emulation's frame time. With this on, a vkCmd*
 * call made by the application only copies its parameters into the command
 * buffer's vk_cmd_queue (Mesa's vk_cmd_enqueue_*); one recording thread per
 * device replays the queue into the driver's real functions in batches, in
 * order, while the application goes on. vkEndCommandBuffer waits until the
 * thread has replayed everything queued so far, then ends the command
 * buffer as before.
 *
 * What the application may change after a call and before vkEndCommandBuffer
 * is what Vulkan already forbids it to change while a command buffer that
 * uses it is recording: a bound descriptor set, an object, the contents of
 * the index buffer of a recorded indexed draw (the driver reads its indices
 * when the draw is recorded; mali_jm_cmd_draw_v7.c index_range). The
 * command's parameters themselves are copied when it is queued.
 *
 * The wrappers (gen_cmd_thread.py) replace the vkCmd* entries of the
 * device's dispatch table, which is also what Mesa's common code and the
 * driver call each other through. On the recording thread a wrapper runs
 * the real function directly (mali_cmd_thread_direct), so a replayed
 * vkCmdBeginRenderPass reaches the driver's vkCmdBeginRendering at once.
 *
 * MALISX2_CMD_THREAD_ONLY=<thread name> limits the queueing to the command
 * buffers begun on threads of that name (an emulator's GPU thread, "GS" in
 * PCSX2); everyone else's record immediately, and their vkEndCommandBuffer
 * does not wait for the thread.
 */
#ifndef MALI_CMD_THREAD_H
#define MALI_CMD_THREAD_H

#include <stdbool.h>

#include "vk_command_buffer.h"
#include "vk_dispatch_table.h"

struct mali_device;

/* True on a device's recording thread only. */
extern __thread bool mali_cmd_thread_tls_direct;

static inline bool
mali_cmd_thread_direct(void)
{
   return mali_cmd_thread_tls_direct;
}

/* Whether cb's commands go through the thread: it was begun on a thread
 * that MALISX2_CMD_THREAD_ONLY lets in (vkBeginCommandBuffer then gives it
 * a vk_cmd_queue). The others record immediately, as without the thread. */
static inline bool
mali_cmd_thread_deferred(VkCommandBuffer cb)
{
   return vk_command_buffer_from_handle(cb)->cmd_queue.ctx != NULL;
}

/* The device's dispatch table as it was before the wrappers went in. */
const struct vk_device_dispatch_table *mali_cmd_thread_real(VkCommandBuffer cb);

/* Hands what is queued in cb over to the recording thread. */
void mali_cmd_thread_kick(VkCommandBuffer cb);

/* After a command was queued: hands the queue over when kick (or, under
 * MALISX2_CMD_THREAD_SYNC, waits for the thread; see mali_cmd_thread.c). */
void mali_cmd_thread_after(VkCommandBuffer cb, bool kick);

/* Hands cb's queue over and waits until the thread has replayed it. */
void mali_cmd_thread_sync_cb(VkCommandBuffer cb);

/* Generated (gen_cmd_thread.py): the vkCmd* wrappers into t. */
void mali_cmd_thread_wrap(struct vk_device_dispatch_table *t);

/* At device creation, after every other change to dev->vk.dispatch_table:
 * starts the thread and installs the wrappers when MALISX2_CMD_THREAD is
 * set to a non-zero number. Nothing changes otherwise. */
void mali_cmd_thread_init(struct mali_device *dev);

/* At device destruction, first: waits for the thread and stops it. */
void mali_cmd_thread_finish(struct mali_device *dev);

/* malisx2's own vkCmd* commands (mali_GetDeviceProcAddr): the wrapper for
 * name when the thread is on, real otherwise. */
PFN_vkVoidFunction mali_cmd_thread_own_proc(struct vk_device *dev, const char *name,
                                            PFN_vkVoidFunction real);

#endif
