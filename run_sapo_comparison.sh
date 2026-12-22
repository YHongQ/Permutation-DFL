#!/usr/bin/env bash
# Run the controlled Vanilla-SGD baseline first, then SAPO.
# Launch this script with nohup; each experiment has its own log and result dir.
set -Eeuo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="${PROJECT_DIR}/experiment"
cd "${EXPERIMENT_DIR}"

RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${LOG_DIR:-${EXPERIMENT_DIR}/logs/sapo_comparison_${RUN_ID}}"
RESULT_ROOT="${RESULT_ROOT:-${EXPERIMENT_DIR}/results/sapo_comparison_${RUN_ID}}"
mkdir -p "${LOG_DIR}" "${RESULT_ROOT}"
exec > >(tee -a "${LOG_DIR}/launcher.log") 2>&1

echo "============================================================"
echo "SAPO comparison launcher"
echo "Project:      ${PROJECT_DIR}"
echo "Experiment:   ${EXPERIMENT_DIR}"
echo "Run ID:       ${RUN_ID}"
echo "Logs:         ${LOG_DIR}"
echo "Results:      ${RESULT_ROOT}"
echo "Order:        Vanilla SGD -> SAPO (strictly sequential)"
echo "============================================================"

# Locate and activate the requested Conda environment in non-interactive shells.
if [[ -n "${CONDA_BASE:-}" ]]; then
    CONDA_SH="${CONDA_BASE}/etc/profile.d/conda.sh"
elif command -v conda >/dev/null 2>&1; then
    CONDA_BASE="$(conda info --base)"
    CONDA_SH="${CONDA_BASE}/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/miniconda3/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="${HOME}/miniconda3/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/miniforge3/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="${HOME}/miniforge3/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/mambaforge/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="${HOME}/mambaforge/etc/profile.d/conda.sh"
elif [[ -f "${HOME}/anaconda3/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="${HOME}/anaconda3/etc/profile.d/conda.sh"
elif [[ -f "/opt/conda/etc/profile.d/conda.sh" ]]; then
    CONDA_SH="/opt/conda/etc/profile.d/conda.sh"
else
    echo "[ERROR] Cannot locate conda.sh. Set CONDA_BASE to your Conda installation."
    exit 127
fi

if [[ ! -f "${CONDA_SH}" ]]; then
    echo "[ERROR] Conda activation script not found: ${CONDA_SH}"
    echo "        Set CONDA_BASE to the directory containing etc/profile.d/conda.sh."
    exit 127
fi

# shellcheck disable=SC1090
source "${CONDA_SH}"
conda activate Py310
if [[ "${CONDA_DEFAULT_ENV:-}" != "Py310" ]]; then
    echo "[ERROR] Failed to activate Conda environment Py310."
    exit 1
fi
echo "[ENV] CONDA_DEFAULT_ENV=${CONDA_DEFAULT_ENV}"
echo "[ENV] Python: $(command -v python)"
python --version
python -c 'import torch; print("[ENV] PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())'

run_experiment_job() {
    local name="$1"
    local config_file="$2"
    local result_dir="$3"
    local log_file="${LOG_DIR}/${name}.log"
    local pid_file="${LOG_DIR}/${name}.pid"
    local pid

    if [[ ! -f "${config_file}" ]]; then
        echo "[ERROR] Config not found: ${config_file}"
        return 2
    fi

    echo
    echo "[START] ${name}"
    echo "        Config:  ${config_file}"
    echo "        Result:  ${result_dir}"
    echo "        Log:     ${log_file}"

    # Each Python job is detached from the terminal and writes all output to its log.
    nohup python -u run_experiment.py \
        --config "${config_file}" \
        --result-dir "${result_dir}" \
        > "${log_file}" 2>&1 < /dev/null &
    pid=$!
    echo "${pid}" > "${pid_file}"
    echo "[PID] ${name}: ${pid}"

    # Do not start the next experiment until this one exits successfully.
    if wait "${pid}"; then
        echo "[DONE] ${name} finished successfully at $(date '+%F %T')."
        return 0
    else
        local status=$?
        echo "[ERROR] ${name} exited with status ${status}."
        echo "[ERROR] The next experiment will NOT be started."
        echo "[ERROR] Inspect log: ${log_file}"
        return "${status}"
    fi
}

# 1) Vanilla SGD control: same shared initialization, without SAPO.
run_experiment_job \
    "vanilla" \
    "config/config_sapo_compare_vanilla.yaml" \
    "${RESULT_ROOT}/vanilla"

# 2) Start SAPO only after the vanilla run completed successfully.
run_experiment_job \
    "sapo" \
    "config/config_sapo_compare.yaml" \
    "${RESULT_ROOT}/sapo"

echo
echo "[ALL DONE] Both comparison experiments completed successfully."
echo "Vanilla log: ${LOG_DIR}/vanilla.log"
echo "SAPO log:    ${LOG_DIR}/sapo.log"
echo "Results:     ${RESULT_ROOT}"
