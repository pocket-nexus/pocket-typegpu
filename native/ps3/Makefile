# Standalone PS3 Homebrew Makefile for Pocket TypeGPU (TGPU00001).
# Reuses PocketJS native QuickJS + RSX 2D HUD + DevShell libraries while linking
# pocket-typegpu's programmable RSX NV40 + Cell 6xSPU compute engine.
POCKETJS_ROOT          ?= /pocketjs
TGPU_ROOT              ?= /work
PLATFORM               := $(POCKETJS_ROOT)/platforms/ps3
POCKET_PS3_PROG        := $(POCKETJS_ROOT)/programs/ps3
GUEST                  := $(POCKETJS_ROOT)/engine/guest-quickjs
NATIVE_QUICKJS         := $(POCKETJS_ROOT)/programs/native/quickjs
NATIVE_PROGRAM_INCLUDE := $(POCKETJS_ROOT)/programs/native/runtime/include
CONTRACTS              := $(POCKETJS_ROOT)/contracts/generated

BUILD                  := $(TGPU_ROOT)/.build/ps3-native
RUST_LIB               := $(POCKETJS_ROOT)/.pocket-build/native/ps3/powerpc64-sony-ps3/release/libpocket_native_program.a
QJS_DIR                := $(POCKETJS_ROOT)/.pocket-build/native/ps3/quickjs
PROFILE_DIR            := $(POCKETJS_ROOT)/.pocket-build/ps3-runtime
OUT_DIR                := $(TGPU_ROOT)/.build/ps3-out
OUT_EBOOT              := $(OUT_DIR)/EBOOT.BIN
OUT_PKG                := $(OUT_DIR)/pocket-typegpu-ps3.pkg

TARGET                 := pocket-typegpu-ps3
TITLE                  ?= Pocket TypeGPU
APPID                  ?= TGPU00001
CONTENTID              ?= UP0001-$(APPID)_00-0000000000000000
POCKETJS_TARGET        ?= ps3-runtime
POCKETJS_HOST_ABI      ?= 12

include $(PSL1GHT)/ppu_rules

ARCH     := -mcpu=cell $(MACHDEP)
INCLUDES := -I$(BUILD) -I$(PROFILE_DIR) -I$(CONTRACTS) -I$(PLATFORM) -I$(POCKET_PS3_PROG) \
            -I$(TGPU_ROOT)/native/ps3 -I$(GUEST)/include \
            -I$(NATIVE_QUICKJS) -I$(NATIVE_PROGRAM_INCLUDE) \
            -isystem $(QJS_DIR) $(LIBPSL1GHT_INC)

CFLAGS   := -Wall -Wextra -Werror -O2 -g -std=gnu11 $(ARCH) -DPOCKET_QJS_BELLARD $(INCLUDES)
LDFLAGS  := $(ARCH) -Wl,--gc-sections -Wl,-Map,$(BUILD)/$(TARGET).map
LIBS     := $(LIBPSL1GHT_LIB) -lrsx -lgcm_sys -lio -lsysutil -lnet -lsysmodule -lrt -llv2 -lm

SPU_CC   := $(PS3DEV)/spu/bin/spu-gcc
SPU_FLAGS:= -Wall -Wextra -Werror -O3 -std=gnu11 -I$(PS3DEV)/spu/include -I$(TGPU_ROOT)/native/ps3 -I$(TGPU_ROOT)/generated/spu
SPU_LIBS := -L$(PS3DEV)/spu/lib -lspudma -lsputhread -lm

SHADERS  := $(BUILD)/ui_vp.h $(BUILD)/ui_fp.h \
            $(BUILD)/blit_vp.h $(BUILD)/blit_fp.h \
            $(BUILD)/tgpu_spu_worker_elf.h

OBJECTS  := $(addprefix $(BUILD)/,main.o rsx_tgpu.o tgpu_spu.o tgpu_js.o \
            package_source.o hooks.o rsx_driver.o input.o input_source.o devshell.o \
            ui_vp.o ui_fp.o blit_vp.o blit_fp.o tgpu_spu_worker_elf.o \
            canonical_guest.o qjs_program.o)

ELF      := $(BUILD)/$(TARGET).elf
STRIPPED := $(BUILD)/$(TARGET).stripped.elf

.DEFAULT_GOAL := pkg_all
.PHONY: pkg_all clean

pkg_all: $(OUT_EBOOT) $(OUT_PKG)

$(BUILD):
	mkdir -p $@

$(BUILD)/ui_vp.vpo: $(PLATFORM)/shaders/ui.vp | $(BUILD)
	cgcomp -a -v $< $@
$(BUILD)/ui_vp.h $(BUILD)/ui_vp.s &: $(BUILD)/ui_vp.vpo
	raw2h $< $(BUILD)/ui_vp.h $(BUILD)/ui_vp.s ui_vp_vpo
$(BUILD)/ui_vp.o: $(BUILD)/ui_vp.s
	$(CC) $(ARCH) -c $< -o $@

$(BUILD)/ui_fp.fpo: $(PLATFORM)/shaders/ui.fp | $(BUILD)
	cgcomp -a -f $< $@
$(BUILD)/ui_fp.h $(BUILD)/ui_fp.s &: $(BUILD)/ui_fp.fpo
	raw2h $< $(BUILD)/ui_fp.h $(BUILD)/ui_fp.s ui_fp_fpo
$(BUILD)/ui_fp.o: $(BUILD)/ui_fp.s
	$(CC) $(ARCH) -c $< -o $@

$(BUILD)/blit_vp.vpo: $(TGPU_ROOT)/native/ps3/shaders/blit.vp | $(BUILD)
	cgcomp -a -v $< $@
$(BUILD)/blit_vp.h $(BUILD)/blit_vp.s &: $(BUILD)/blit_vp.vpo
	raw2h $< $(BUILD)/blit_vp.h $(BUILD)/blit_vp.s blit_vp_vpo
$(BUILD)/blit_vp.o: $(BUILD)/blit_vp.s
	$(CC) $(ARCH) -c $< -o $@

$(BUILD)/blit_fp.fpo: $(TGPU_ROOT)/native/ps3/shaders/blit.fp | $(BUILD)
	cgcomp -a -f $< $@
$(BUILD)/blit_fp.h $(BUILD)/blit_fp.s &: $(BUILD)/blit_fp.fpo
	raw2h $< $(BUILD)/blit_fp.h $(BUILD)/blit_fp.s blit_fp_fpo
$(BUILD)/blit_fp.o: $(BUILD)/blit_fp.s
	$(CC) $(ARCH) -c $< -o $@

$(BUILD)/tgpu_spu_worker.elf: $(TGPU_ROOT)/native/ps3/tgpu_spu_worker.c $(TGPU_ROOT)/native/ps3/tgpu_spu_protocol.h $(TGPU_ROOT)/generated/spu/tgpu_generated_kernels.h | $(BUILD)
	$(SPU_CC) $(SPU_FLAGS) $< $(SPU_LIBS) -o $@
$(BUILD)/tgpu_spu_worker_elf.h $(BUILD)/tgpu_spu_worker_elf.s &: $(BUILD)/tgpu_spu_worker.elf
	raw2h $< $(BUILD)/tgpu_spu_worker_elf.h $(BUILD)/tgpu_spu_worker_elf.s tgpu_spu_worker_elf
$(BUILD)/tgpu_spu_worker_elf.o: $(BUILD)/tgpu_spu_worker_elf.s
	$(CC) $(ARCH) -c $< -o $@

$(BUILD)/main.o: $(TGPU_ROOT)/native/ps3/main.c $(SHADERS) | $(BUILD)
	$(CC) $(CFLAGS) -DPOCKETJS_HOST_ABI=$(POCKETJS_HOST_ABI) -c $< -o $@
$(BUILD)/rsx_tgpu.o: $(TGPU_ROOT)/native/ps3/rsx_tgpu.c $(TGPU_ROOT)/native/ps3/rsx_tgpu.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/tgpu_spu.o: $(TGPU_ROOT)/native/ps3/tgpu_spu.c $(TGPU_ROOT)/native/ps3/tgpu_spu.h $(TGPU_ROOT)/native/ps3/tgpu_spu_protocol.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/tgpu_js.o: $(TGPU_ROOT)/native/ps3/tgpu_js.c $(TGPU_ROOT)/native/ps3/tgpu_js.h $(TGPU_ROOT)/native/ps3/rsx_tgpu.h $(TGPU_ROOT)/native/ps3/tgpu_spu.h | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@

$(BUILD)/package_source.o: $(POCKET_PS3_PROG)/package_source.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/hooks.o: $(PLATFORM)/hooks.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/rsx_driver.o: $(PLATFORM)/rsx_driver.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/input.o: $(PLATFORM)/input.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/input_source.o: $(PLATFORM)/input_source.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/devshell.o: $(PLATFORM)/devshell.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/canonical_guest.o: $(GUEST)/src/guest.c | $(BUILD)
	$(CC) $(CFLAGS) -c $< -o $@
$(BUILD)/qjs_program.o: $(NATIVE_QUICKJS)/pocket_qjs_program.c | $(BUILD)
	$(CC) $(CFLAGS) -DPOCKET_QJS_HOST_PROFILE -DPOCKETJS_TARGET_ID='"$(POCKETJS_TARGET)"' -DPOCKETJS_HOST_ABI=$(POCKETJS_HOST_ABI) -c $< -o $@

$(ELF): $(OBJECTS) $(RUST_LIB) $(QJS_DIR)/libquickjs.a
	$(CC) $(LDFLAGS) $(OBJECTS) $(RUST_LIB) $(QJS_DIR)/libquickjs.a $(LIBS) -o $@

$(STRIPPED): $(ELF)
	$(STRIP) $< -o $@
	$(SPRX) $@

$(OUT_EBOOT): $(STRIPPED)
	mkdir -p $(dir $@)
	$(FSELF_NPDRM) $< $@

$(OUT_PKG): $(OUT_EBOOT)
	mkdir -p $(BUILD)/pkg/USRDIR $(dir $@)
	cp $(OUT_EBOOT) $(BUILD)/pkg/USRDIR/EBOOT.BIN
	cp $(ICON0) $(BUILD)/pkg/ICON0.PNG
	@if [ -n "$(TGPU_BUNDLE_FILE)" ] && [ -f "$(TGPU_BUNDLE_FILE)" ]; then cp "$(TGPU_BUNDLE_FILE)" $(BUILD)/pkg/USRDIR/app.pkb; fi
	$(SFO) --title "$(TITLE)" --appid "$(APPID)" -f $(SFOXML) $(BUILD)/pkg/PARAM.SFO
	$(PKG) --contentid $(CONTENTID) $(BUILD)/pkg/ $@ >/dev/null
