# -*- mode: python ; coding: utf-8 -*-


a = Analysis(
    ['MotionTuning_gui_Beta_V1_1.py'],
    pathex=['E:/test/app'],
    binaries=[],
    datas=[],
    hiddenimports=['scipy.ndimage', 'MotionTuning_Beta_V1_1', 'MotionTuning_viewer_Beta_V1_1', 'MotionTuning_gl_Beta_V1_1', 'pyglet'],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.datas,
    [],
    name='MotionTuning Beta V.1.1',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
