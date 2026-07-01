#!/bin/bash
# ============================================================================
# install_alpha_moe_for_vllm.sh  -  从 alpha-moe 源码到 vllm 可用, 一键搞定
#
# 做 3 件事:
#   1. 编译 alpha_moe*.so                           (~5-10min 首次)
#   2. 生成并 pip install 一个极薄的 vllm plugin shim
#      (vllm 只从 entry_points("vllm.general_plugins") 发现 plugin,
#       shim 唯一职责是把这个 entry_point 挂上, 让 vllm 启动时
#       自动调 alpha_moe_python.vllm_integration.register_alpha_moe_w4a8())
#   3. 打印后续 vllm serve 需要 export 的环境变量
#
# 为什么 shim 不能直接写在 alpha-moe 的 pyproject.toml 里:
#   会把 vllm 变成 alpha-moe 的硬依赖, 破坏 alpha-moe 独立在
#   sglang / 裸 test 场景使用的能力. 所以 shim 必须是独立的小包.
#
# 所有产物统一放在一个 cache 目录, 不污染 repo 工作区:
#   $HOME/.cache/alpha-moe/<abi-tag>/
#     ├── alpha_moe*.so
#     ├── alpha_moe_python/   configs/   csrc/    (rsync 自 SRC_DIR)
#     └── _plugin_pkg/                            (本脚本生成, 下划线前缀
#         ├── pyproject.toml                       避免被 python 当命名空间
#         └── alpha_moe_vllm_plugin/__init__.py    包与 venv editable 冲突)
#
# 用法:
#   bash install_alpha_moe_for_vllm.sh                    # 一键跑
#   ALPHA_MOE_ENABLE=0 bash install_alpha_moe_for_vllm.sh # 卸载 plugin
#   FORCE_REBUILD=1    bash install_alpha_moe_for_vllm.sh # 强制重编 .so
#
# 可覆盖变量 (通常不用设, 都能自动发现):
#   VENV_PYTHON          装有 vllm 的 python
#   ALPHA_MOE_SRC_DIR    alpha-moe 源码根 (默认: 脚本所在目录)
#   ALPHA_MOE_BUILD_DIR  产物目录 (默认: $HOME/.cache/alpha-moe/<abi-tag>)
# ============================================================================
set -euo pipefail

log() { echo "[install_alpha_moe] $*"; }
die() { echo "[install_alpha_moe][error] $*" >&2; exit 1; }

# ---------- 1. 找一个装了 vllm 的 python ----------
# plugin 必须装到 vllm 所在 env, 否则 entry_point 不会被 vllm 发现
_find_python_with_vllm() {
  local candidates=()
  [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]] \
    && candidates+=("${VIRTUAL_ENV}/bin/python")
  command -v python3 >/dev/null 2>&1 && candidates+=("$(command -v python3)")
  command -v python  >/dev/null 2>&1 && candidates+=("$(command -v python)")
  candidates+=("/opt/dynamo/venv/bin/python")

  for py in "${candidates[@]}"; do
    [[ -x "$py" ]] || continue
    if "$py" -c "import vllm" >/dev/null 2>&1; then
      echo "$py"; return 0
    fi
  done
  return 1
}

if [[ -n "${VENV_PYTHON:-}" ]]; then
  [[ -x "${VENV_PYTHON}" ]] || die "VENV_PYTHON 不可执行: ${VENV_PYTHON}"
  "${VENV_PYTHON}" -c "import vllm" >/dev/null 2>&1 \
    || die "VENV_PYTHON=${VENV_PYTHON} 里没有 vllm"
  log "使用 VENV_PYTHON=${VENV_PYTHON} (来自 env)"
else
  VENV_PYTHON=$(_find_python_with_vllm) || die \
"未找到装有 vllm 的 python. 请 activate vllm venv, 或 export VENV_PYTHON=/path/to/python"
  log "自动发现 VENV_PYTHON=${VENV_PYTHON}"
fi

# 一律用 "<python> -m pip", 避免 pip 可执行文件指向别的 python
PIP_CMD=("${VENV_PYTHON}" -m pip)

# ---------- 2. 快速回退 ----------
if [[ "${ALPHA_MOE_ENABLE:-1}" != "1" ]]; then
  log "ALPHA_MOE_ENABLE=0, 卸载 plugin"
  "${PIP_CMD[@]}" uninstall -y alpha-moe-vllm-plugin 2>/dev/null || true
  cat <<'EOF'

── 回退完成 ── 后续 vllm 启动:
  unset VLLM_PLUGINS ALPHA_MOE_CONFIG_W4A8
  vllm serve ...   # 走 vllm 原生 cutlass W4A8 (受 intermediate%256==0 限制)
EOF
  exit 0
fi

# ---------- 3. 找 alpha-moe 源码 ----------
_SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
_is_alpha_moe_src() {
  [[ -f "$1/setup.py" && -d "$1/csrc" && -d "$1/alpha_moe_python" ]]
}

if [[ -n "${ALPHA_MOE_SRC_DIR:-}" ]]; then
  _is_alpha_moe_src "${ALPHA_MOE_SRC_DIR}" \
    || die "ALPHA_MOE_SRC_DIR=${ALPHA_MOE_SRC_DIR} 不像 alpha-moe 源码 (需含 setup.py+csrc/+alpha_moe_python/)"
  log "使用 ALPHA_MOE_SRC_DIR=${ALPHA_MOE_SRC_DIR} (来自 env)"
else
  for candidate in "${_SCRIPT_DIR}" "$(pwd)"; do
    if _is_alpha_moe_src "${candidate}"; then
      ALPHA_MOE_SRC_DIR="${candidate}"; break
    fi
  done
  [[ -n "${ALPHA_MOE_SRC_DIR:-}" ]] \
    || die "未找到 alpha-moe 源码. 请 export ALPHA_MOE_SRC_DIR=/path/to/alpha-moe"
  log "自动发现 ALPHA_MOE_SRC_DIR=${ALPHA_MOE_SRC_DIR}"
fi

# ---------- 4. ABI 指纹 + BUILD_DIR ----------
# 为什么不原地 build: 保护 repo 干净, 支持多 venv 不同 ABI 共存, 支持只读源码
_ABI_TAG=$("${VENV_PYTHON}" -c "
import sys, torch
v = sys.version_info
abi = '1' if torch._C._GLIBCXX_USE_CXX11_ABI else '0'
cuda = (torch.version.cuda or 'nocu').replace('.', '')
print(f'py{v.major}{v.minor}-torch{torch.__version__.split(\"+\")[0]}-cxx{abi}-cu{cuda}')
")
log "venv ABI tag: ${_ABI_TAG}"

ALPHA_MOE_BUILD_DIR=${ALPHA_MOE_BUILD_DIR:-${HOME}/.cache/alpha-moe/${_ABI_TAG}}
# 关键: PLUGIN_DIR 目录名必须避开 "alpha_moe_vllm_plugin" (真 package 名),
# 否则 launcher 将 BUILD_DIR 加到 PYTHONPATH 后, python 会把这个不含
# __init__.py 的子目录当作命名空间包, shadow 掉 venv 里 editable 安装的
# 真 package, 导致 vllm plugin loader 报
# "module 'alpha_moe_vllm_plugin' has no attribute 'register'".
# 用下划线前缀命名, python 不会视其为合法顶层 package。
PLUGIN_DIR="${ALPHA_MOE_BUILD_DIR}/_plugin_pkg"
log "ALPHA_MOE_BUILD_DIR=${ALPHA_MOE_BUILD_DIR}"

# ---------- 5. 同步源码到 BUILD_DIR ----------
# 首次和增量都走同一套 rsync 白名单, 保证只带源码不带:
#   .git/           (共享 SRC 时可能几百 MB)
#   build/ *.so *.egg-info/  (SRC 里若有污染, 也不带过来)
#   _plugin_pkg/    (保护后面第 6 步生成的 shim; 也顺带排除同名旧目录)
mkdir -p "${ALPHA_MOE_BUILD_DIR}"
if command -v rsync >/dev/null 2>&1; then
  if [[ -z "$(ls -A "${ALPHA_MOE_BUILD_DIR}" 2>/dev/null)" ]]; then
    log "首次同步源码: ${ALPHA_MOE_SRC_DIR} -> ${ALPHA_MOE_BUILD_DIR}"
  else
    log "build dir 已存在, 增量同步源码 (保留 .so/build/plugin/)"
  fi
  rsync -a --update \
    --include='*/' \
    --include='*.py' --include='*.json' --include='*.cpp' --include='*.cu' \
    --include='*.h' --include='*.cuh' --include='*.txt' --include='*.toml' \
    --include='LICENSE' --include='README*' \
    --exclude='build/' --exclude='__pycache__/' --exclude='*.so' \
    --exclude='*.egg-info/' --exclude='.git/' \
    --exclude='_plugin_pkg/' --exclude='alpha_moe_vllm_plugin/' \
    --exclude='*' \
    "${ALPHA_MOE_SRC_DIR}/" "${ALPHA_MOE_BUILD_DIR}/"
else
  # rsync 不存在的兜底: cp -a (等价 -dpR, 保留 mtime/权限, 不然 mtime
  # 会被刷成 now, 下一次 .so 新旧比较永远判为"源码变了"→ 无谓重编)
  if [[ ! -f "${ALPHA_MOE_BUILD_DIR}/setup.py" ]]; then
    log "rsync 不可用, 用 cp -a (含 .git/, 可能较大; 建议安装 rsync)"
    cp -a "${ALPHA_MOE_SRC_DIR}/." "${ALPHA_MOE_BUILD_DIR}/"
    rm -rf "${ALPHA_MOE_BUILD_DIR}/.git"
  else
    log "rsync 不可用且 build dir 已存在, 跳过源码同步"
    log "  (源码改动不会同步到 BUILD_DIR, 建议 apt install rsync)"
  fi
fi

# ---------- 6. 生成 plugin shim (若不存在) ----------
# 极薄的适配层, 唯一职责: 通过 entry_point 让 vllm 启动时发现并调
# alpha_moe_python.vllm_integration.register_alpha_moe_w4a8()
if [[ ! -f "${PLUGIN_DIR}/pyproject.toml" ]]; then
  log "生成 plugin shim -> ${PLUGIN_DIR}"
  mkdir -p "${PLUGIN_DIR}/alpha_moe_vllm_plugin"

  cat >"${PLUGIN_DIR}/pyproject.toml" <<'PYPROJECT_EOF'
[build-system]
requires = ["setuptools>=61", "wheel"]
build-backend = "setuptools.build_meta"

[project]
name = "alpha-moe-vllm-plugin"
version = "0.1.0"
description = "vLLM general-plugin shim that registers the alpha-moe W4A8 MoE method."
requires-python = ">=3.10"
# NOTE: no runtime dep on `alpha_moe` here. The .so / sources live in the
# alpha-moe repo and are added to PYTHONPATH by the launcher script.
# register() handles ImportError gracefully.

[project.entry-points."vllm.general_plugins"]
alpha_moe_w4a8 = "alpha_moe_vllm_plugin:register"

[tool.setuptools]
packages = ["alpha_moe_vllm_plugin"]
PYPROJECT_EOF

  cat >"${PLUGIN_DIR}/alpha_moe_vllm_plugin/__init__.py" <<'INIT_EOF'
"""vLLM general-plugin entry point for alpha-moe W4A8.

Discovered by vLLM via the ``vllm.general_plugins`` entry-point group.
When ``VLLM_PLUGINS`` includes ``alpha_moe_w4a8`` (or is unset), vLLM
calls :func:`register` once per process (engine main + each worker)
before any FusedMoE layer is constructed.

The actual monkey-patch lives in the alpha-moe repo at
``alpha_moe_python.vllm_integration``; this package is just the thin
adapter that makes vLLM discover and run it.
"""

import logging
import os

logger = logging.getLogger(__name__)


def register() -> None:
    """Install the alpha-moe W4A8 MoE method into vLLM.

    Idempotent. Safe to call from multiple processes (each worker calls
    it once). If ``alpha_moe`` or ``alpha_moe_python`` is not importable,
    we log a warning and return without raising so that vLLM startup is
    not blocked.
    """
    try:
        # Imported for side effect: registers torch.ops.alpha_moe.*.
        import alpha_moe  # noqa: F401
        from alpha_moe_python.vllm_integration import (
            register_alpha_moe_w4a8,
        )
    except ImportError as exc:
        logger.warning(
            "[alpha_moe_vllm_plugin] alpha-moe not importable (%s); "
            "skipping W4A8 patch. PYTHONPATH=%s",
            exc,
            os.environ.get("PYTHONPATH", ""),
        )
        return

    register_alpha_moe_w4a8()
    logger.info("[alpha_moe_vllm_plugin] alpha-moe W4A8 patch registered")
INIT_EOF
else
  log "plugin shim 已存在: ${PLUGIN_DIR}"
fi

# ---------- 7. 编译 alpha_moe*.so ----------
# 触发重编的 3 个条件:
#   1. FORCE_REBUILD=1 (显式强制)
#   2. .so 不存在
#   3. 任何 .cu/.cuh/.cpp/.h/setup.py 比 .so 新 (源码改过但用户忘了 FORCE_REBUILD)
NEED_BUILD=0
# 用 shopt nullglob + 数组, 而非 ls | head, 避免 set -e/pipefail 在
# .so 不存在时误退出
shopt -s nullglob
_SO_FILES=("${ALPHA_MOE_BUILD_DIR}"/alpha_moe*.so)
shopt -u nullglob
_SO_FILE="${_SO_FILES[0]:-}"
if [[ "${FORCE_REBUILD:-0}" == "1" ]]; then
  log "FORCE_REBUILD=1"; NEED_BUILD=1
elif [[ -z "${_SO_FILE}" ]]; then
  log ".so missing, 需要编译"; NEED_BUILD=1
else
  # find CUDA/C++ 源码里比 .so 新的文件; -quit 找到一个就停
  _NEWER=$(find "${ALPHA_MOE_BUILD_DIR}/csrc" "${ALPHA_MOE_BUILD_DIR}/setup.py" \
    \( -name '*.cu' -o -name '*.cuh' -o -name '*.cpp' -o -name '*.h' -o -name 'setup.py' \) \
    -newer "${_SO_FILE}" -print -quit 2>/dev/null)
  if [[ -n "${_NEWER}" ]]; then
    log "检测到源码变更 (${_NEWER} 比 .so 新), 需要重编"
    NEED_BUILD=1
  else
    log ".so 已存在且源码无变更: ${_SO_FILE}"
  fi
fi

if [[ "${NEED_BUILD}" == "1" ]]; then
  log "编译 alpha_moe extension (~5-10min, TORCH_CUDA_ARCH_LIST=9.0a)..."
  (
    cd "${ALPHA_MOE_BUILD_DIR}"
    # pip 参数说明:
    #   --no-build-isolation: 复用 venv 里的 setuptools/wheel/torch,
    #                         不新建临时 venv (省 pypi 下载 setuptools)
    #   --no-index --no-deps: 完全不联网, 只装本地路径, 不解析依赖
    #                         (alpha_moe_python 无 runtime deps, 走 setup.py
    #                          直接编 CUDA 扩展就够了)
    "${PIP_CMD[@]}" install -e . --no-build-isolation --no-index --no-deps 2>&1 | tail -40
  ) || die "alpha_moe build 失败"
  ls "${ALPHA_MOE_BUILD_DIR}"/alpha_moe*.so >/dev/null 2>&1 \
    || die "build 完成但没找到 .so"
  log ".so build OK: $(ls "${ALPHA_MOE_BUILD_DIR}"/alpha_moe*.so)"
fi

# ---------- 8. 安装 plugin ----------
# --no-index --no-deps: 纯本地目录, 无 runtime deps, 不需要联网
log "pip install -e ${PLUGIN_DIR} (offline)"
"${PIP_CMD[@]}" install -e "${PLUGIN_DIR}" \
  --no-build-isolation --no-index --no-deps 2>&1 | tail -5

# ---------- 9. 验证 ----------
log "验证 entry_point 注册..."
"${VENV_PYTHON}" -c "
from importlib.metadata import entry_points
eps = list(entry_points(group='vllm.general_plugins'))
matched = [ep for ep in eps if ep.name == 'alpha_moe_w4a8']
assert matched, 'alpha_moe_w4a8 entry_point NOT registered'
print('  entry_point:', matched[0])
"

log "验证 alpha_moe .so import..."
_TORCH_LIB=$("${VENV_PYTHON}" -c "import torch,os; print(os.path.join(os.path.dirname(torch.__file__),'lib'))")
LD_LIBRARY_PATH="${_TORCH_LIB}:${LD_LIBRARY_PATH:-}" \
PYTHONPATH="${ALPHA_MOE_BUILD_DIR}:${PYTHONPATH:-}" \
"${VENV_PYTHON}" -c "
import alpha_moe
import alpha_moe_python
from alpha_moe_python.vllm_integration import register_alpha_moe_w4a8
print('  alpha_moe    ok:', alpha_moe.__file__)
print('  alpha_moe_py ok:', alpha_moe_python.__file__)
print('  register fn  ok:', register_alpha_moe_w4a8)
"

# ---------- 10. 打印 export ----------
_W4A8_CFG="${ALPHA_MOE_BUILD_DIR}/configs/moe_jit_512_256_4096_w4a8.json"
cat <<EOF

════════════════════════════════════════════════════════════════════════════
安装完成. 所有产物统一在: ${ALPHA_MOE_BUILD_DIR}
  ├── alpha_moe*.so
  ├── alpha_moe_python/  configs/  csrc/
  └── _plugin_pkg/   (pip install -e 已装到 venv 为 alpha_moe_vllm_plugin)

启动 vllm serve 前 export:

export LD_LIBRARY_PATH="${_TORCH_LIB}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
export PYTHONPATH="${ALPHA_MOE_BUILD_DIR}\${PYTHONPATH:+:\$PYTHONPATH}"
export VLLM_PLUGINS="alpha_moe_w4a8"
export VLLM_USE_DEEP_GEMM=0
$([[ -f "${_W4A8_CFG}" ]] && echo "export ALPHA_MOE_CONFIG_W4A8=\"${_W4A8_CFG}\"" \
  || echo "# WARN: tuned config not found: ${_W4A8_CFG}")

# alpha-moe W4A8 不支持 EP, 必须 TP-only:
vllm serve <MODEL> --tensor-parallel-size 8   # 不要加 --enable-expert-parallel
════════════════════════════════════════════════════════════════════════════
EOF
