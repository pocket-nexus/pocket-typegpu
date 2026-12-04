/* PlayStation 3 Cell 6xSPU Universal Compute Host Controller for pocket-typegpu (M2.4). */
#include "tgpu_spu.h"
#include "tgpu_spu_protocol.h"
#include <lv2/spu.h>
#include <malloc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/spu.h>
#include <sys/systime.h>

static inline void ppu_sync(void) {
  __asm__ volatile("sync" ::: "memory");
}

static uint64_t now_us(void) {
  u64 sec = 0, nsec = 0;
  sysGetCurrentTime(&sec, &nsec);
  return (uint64_t)sec * 1000000ull + (uint64_t)(nsec / 1000ull);
}

struct tgpu_spu {
  sysSpuImage image;
  bool image_loaded;
  sys_spu_group_t group;
  bool group_created;
  bool group_started;
  sys_spu_thread_t threads[TGPU_SPU_WORKERS];
  uint32_t active_spus;
  volatile TgpuSpuJob *jobs;
  uint32_t next_seq;
  TgpuSpuStats stats;
};

tgpu_spu *tgpu_spu_create(const void *spu_elf, size_t spu_elf_size) {
  if (!spu_elf || spu_elf_size == 0) return NULL;
  tgpu_spu *s = (tgpu_spu *)calloc(1, sizeof *s);
  if (!s) return NULL;

  sysSpuInitialize(TGPU_SPU_WORKERS, 0);
  if (sysSpuImageImport(&s->image, spu_elf, 0) != 0) {
    free(s);
    return NULL;
  }
  s->image_loaded = true;

  s->jobs = (volatile TgpuSpuJob *)memalign(128, sizeof(TgpuSpuJob) * TGPU_SPU_WORKERS);
  if (!s->jobs) {
    tgpu_spu_destroy(s);
    return NULL;
  }
  memset((void *)s->jobs, 0, sizeof(TgpuSpuJob) * TGPU_SPU_WORKERS);

  sysSpuThreadGroupAttribute gattr;
  sysSpuThreadGroupAttributeInitialize(gattr);
  sysSpuThreadGroupAttributeName(gattr, "TgpuSPU");
  sysSpuThreadGroupAttributeType(gattr, SPU_THREAD_GROUP_TYPE_NORMAL);

  if (sysSpuThreadGroupCreate(&s->group, TGPU_SPU_WORKERS, 100, &gattr) != 0) {
    tgpu_spu_destroy(s);
    return NULL;
  }
  s->group_created = true;

  for (uint32_t i = 0; i < TGPU_SPU_WORKERS; i++) {
    sysSpuThreadAttribute tattr;
    sysSpuThreadAttributeInitialize(tattr);
    sysSpuThreadAttributeName(tattr, "TgpuW");
    sysSpuThreadAttributeOption(tattr, SPU_THREAD_ATTR_NONE);

    sysSpuThreadArgument targ;
    sysSpuThreadArgumentInitialize(targ);
    targ.arg0 = (u64)(uintptr_t)&s->jobs[i];

    if (sysSpuThreadInitialize(&s->threads[i], s->group, i, &s->image, &tattr, &targ) != 0) {
      tgpu_spu_destroy(s);
      return NULL;
    }
    s->active_spus++;
  }

  if (sysSpuThreadGroupStart(s->group) != 0) {
    tgpu_spu_destroy(s);
    return NULL;
  }
  s->group_started = true;
  s->stats.active_spus = s->active_spus;
  return s;
}

void tgpu_spu_destroy(tgpu_spu *s) {
  if (!s) return;
  if (s->group_started && s->jobs) {
    uint32_t seq = ++s->next_seq;
    for (uint32_t i = 0; i < s->active_spus; i++) {
      s->jobs[i].cmd = TGPU_SPU_CMD_EXIT;
      ppu_sync();
      s->jobs[i].seq = seq;
    }
    ppu_sync();
    u32 cause = 0, status = 0;
    sysSpuThreadGroupJoin(s->group, &cause, &status);
  }
  if (s->group_created) sysSpuThreadGroupDestroy(s->group);
  if (s->image_loaded) sysSpuImageClose(&s->image);
  if (s->jobs) free((void *)s->jobs);
  free(s);
}

bool tgpu_spu_dispatch(tgpu_spu *s,
                       uint32_t kernel_id,
                       uint32_t dim_x,
                       uint32_t dim_y,
                       const void *uniform_bytes,
                       size_t uniform_size,
                       const void *in_buf,
                       uint32_t in_bytes,
                       void *out_buf,
                       uint32_t out_bytes,
                       uint32_t elem_count,
                       uint32_t elem_bytes) {
  if (!s || !s->group_started || s->active_spus == 0) return false;

  uint64_t t0 = now_us();
  uint32_t seq = ++s->next_seq;

  uint32_t total_units =
    (kernel_id == TGPU_KERNEL_GOL_STEP || kernel_id == TGPU_KERNEL_SLIME_DIFFUSE) ? dim_y : elem_count;
  uint32_t n_spu = s->active_spus;
  uint32_t base = total_units / n_spu;
  uint32_t rem = total_units % n_spu;

  uint32_t cursor = 0;
  for (uint32_t i = 0; i < n_spu; i++) {
    uint32_t span = base + (i < rem ? 1u : 0u);
    TgpuSpuJob j;
    memset(&j, 0, sizeof j);
    j.cmd = TGPU_SPU_CMD_RUN;
    j.kernel_id = kernel_id;
    j.item_start = cursor;
    j.item_end = cursor + span;
    j.dim_x = dim_x;
    j.dim_y = dim_y;
    j.in_ea = (uint64_t)(uintptr_t)in_buf;
    j.out_ea = (uint64_t)(uintptr_t)out_buf;
    j.in_bytes = in_bytes;
    j.out_bytes = out_bytes;
    j.elem_count = elem_count;
    j.elem_bytes = elem_bytes;
    if (uniform_bytes && uniform_size > 0) {
      size_t copy_n = uniform_size > sizeof(j.params) ? sizeof(j.params) : uniform_size;
      memcpy(j.params, uniform_bytes, copy_n);
    }
    j.done_seq = s->jobs[i].done_seq;
    j.seq = s->jobs[i].seq;
    memcpy((void *)&s->jobs[i], &j, sizeof j);
    cursor += span;
  }

  ppu_sync();
  for (uint32_t i = 0; i < n_spu; i++) {
    s->jobs[i].seq = seq;
  }
  ppu_sync();

  for (uint32_t i = 0; i < n_spu; i++) {
    while (s->jobs[i].done_seq != seq) {
      __asm__ volatile("" ::: "memory");
    }
  }
  ppu_sync();

  if (kernel_id == TGPU_KERNEL_SLIME_AGENTS && dim_x > 0) {
    uint32_t *grid = (uint32_t *)(uintptr_t)in_buf;
    const float *agents = (const float *)out_buf;
    const uint32_t sz = dim_x;
    for (uint32_t i = 0; i < elem_count; i++) {
      int32_t ix = (int32_t)agents[i * 4u + 0u];
      int32_t iy = (int32_t)agents[i * 4u + 1u];
      if (ix >= 0 && ix < (int32_t)sz && iy >= 0 && iy < (int32_t)sz) {
        uint32_t *cell = &grid[(uint32_t)iy * sz + (uint32_t)ix];
        uint32_t v = *cell + 145u;
        *cell = v > 255u ? 255u : v;
      }
    }
  }

  uint64_t t1 = now_us();
  s->stats.last_ms = (float)(t1 - t0) * 0.001f;
  s->stats.total_dispatches++;
  return true;
}

bool tgpu_spu_dispatch_generic(tgpu_spu *s, const TgpuSpuGenericDispatch *desc) {
  if (!s || !s->group_started || s->active_spus == 0 || !desc) return false;
  if (desc->buf_count > TGPU_SPU_MAX_BUFFERS) return false;

  uint32_t wg_x = desc->wg_x ? desc->wg_x : 1u;
  uint32_t wg_y = desc->wg_y ? desc->wg_y : 1u;
  uint32_t wg_z = desc->wg_z ? desc->wg_z : 1u;
  uint32_t wg_sx = desc->wg_size_x ? desc->wg_size_x : 64u;
  uint32_t wg_sy = desc->wg_size_y ? desc->wg_size_y : 1u;
  uint32_t wg_sz = desc->wg_size_z ? desc->wg_size_z : 1u;
  uint32_t total_x = desc->total_x ? desc->total_x : wg_x * wg_sx;
  uint32_t total_y = desc->total_y ? desc->total_y : wg_y * wg_sy;
  uint32_t total_z = desc->total_z ? desc->total_z : wg_z * wg_sz;

  uint32_t part_axis = (wg_z > 1u) ? 2u : ((wg_y > 1u) ? 1u : 0u);
  uint32_t axis_wgs = (part_axis == 2u) ? wg_z : ((part_axis == 1u) ? wg_y : wg_x);
  uint32_t items_per_step =
    (part_axis == 2u) ? (total_x * total_y * wg_sz) : ((part_axis == 1u) ? (total_x * wg_sy) : wg_sx);
  uint32_t elem_b = desc->write_elem_bytes ? desc->write_elem_bytes : 4u;
  uint32_t step_bytes = items_per_step * elem_b;

  /* Enforce 16-byte MFC DMA slice alignment on every SPU boundary */
  uint32_t wg_align = 1u;
  if ((step_bytes & 15u) != 0u) {
    if (((step_bytes * 2u) & 15u) == 0u) wg_align = 2u;
    else wg_align = 4u;
  }

  uint64_t t0 = now_us();
  uint32_t seq = ++s->next_seq;
  uint32_t n_spu = s->active_spus;

  uint32_t aligned_chunks = (axis_wgs + wg_align - 1u) / wg_align;
  uint32_t base_c = aligned_chunks / n_spu;
  uint32_t rem_c = aligned_chunks % n_spu;

  uint32_t cursor = 0u;
  for (uint32_t i = 0; i < n_spu; i++) {
    uint32_t span = (base_c + (i < rem_c ? 1u : 0u)) * wg_align;
    uint32_t w_start = cursor;
    uint32_t w_end = cursor + span;
    if (w_start > axis_wgs) w_start = axis_wgs;
    if (w_end > axis_wgs) w_end = axis_wgs;
    cursor = w_end;

    TgpuSpuJob j;
    memset(&j, 0, sizeof j);
    j.cmd = TGPU_SPU_CMD_DISPATCH_GENERIC;
    j.kernel_id = desc->kernel_id;
    j.wg_x = wg_x;
    j.wg_y = wg_y;
    j.wg_z = wg_z;
    j.total_x = total_x;
    j.total_y = total_y;
    j.total_z = total_z;
    j.spu_id = i;
    j.num_spus = n_spu;
    j.wg_start = w_start;
    j.wg_end = w_end;
    j.part_axis = part_axis;
    j.buf_count = desc->buf_count;
    for (uint32_t b = 0; b < desc->buf_count; b++) {
      j.buf_ea[b] = (uint32_t)(uintptr_t)desc->buf_ptrs[b];
      j.buf_bytes[b] = desc->buf_bytes[b];
      j.buf_flags[b] = desc->buf_flags[b];
    }
    if (desc->params && desc->param_floats > 0u) {
      uint32_t n = desc->param_floats > TGPU_SPU_MAX_UNIFORMS ? TGPU_SPU_MAX_UNIFORMS : desc->param_floats;
      memcpy(j.params, desc->params, (size_t)n * sizeof(float));
    }
    j.done_seq = s->jobs[i].done_seq;
    j.seq = s->jobs[i].seq;
    memcpy((void *)&s->jobs[i], &j, sizeof j);
  }

  ppu_sync();
  for (uint32_t i = 0; i < n_spu; i++) {
    s->jobs[i].seq = seq;
  }
  ppu_sync();

  for (uint32_t i = 0; i < n_spu; i++) {
    while (s->jobs[i].done_seq != seq) {
      __asm__ volatile("" ::: "memory");
    }
  }
  ppu_sync();

  uint64_t t1 = now_us();
  s->stats.last_ms = (float)(t1 - t0) * 0.001f;
  s->stats.total_dispatches++;
  return true;
}

void tgpu_spu_get_stats(const tgpu_spu *s, TgpuSpuStats *out) {
  if (!out) return;
  if (!s) {
    memset(out, 0, sizeof *out);
    return;
  }
  *out = s->stats;
}
