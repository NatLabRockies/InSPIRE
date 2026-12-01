#!/bin/bash
#SBATCH --output=scripts/logs/agrivolt-irr-deploy-%x-%j.out
#SBATCH --error=scripts/logs/agrivolt-irr-deploy-%x-%j.err
#SBATCH --time=15:00:00
#SBATCH --partition=shared
# Must be >= number of entries in zarr_names (one exclusive srun step each).
#SBATCH --nodes=11
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=100G
#SBATCH --account=inspire
#SBATCH --mail-user=kate.doubleday@nlr.gov
#SBATCH --mail-type=ALL

set -euo pipefail

source scripts/_env_utils.sh
FINAL_DIR="$(get_inspire_agrivolt_final_dir)"

module load anaconda3
# S3 upload needs boto3; dedicated boto env (not geospatial/render)
source activate "${HOME}/.conda-envs/boto"

# Keep DNS/socket pressure low on Kestrel compute nodes (override as needed).
export S3_UPLOAD_WORKERS="${S3_UPLOAD_WORKERS:-8}"
export S3_UPLOAD_RETRIES="${S3_UPLOAD_RETRIES:-8}"

# Local zarr dir names (passed to s3_upload.py; --rotate-prefix remaps 06..11 on S3 only).
# For a partial resume, shrink this list AND set #SBATCH --nodes to match.
zarr_names=("01.zarr" "02.zarr" "03.zarr" "04.zarr" "05.zarr" "06.zarr" "07.zarr" "08.zarr" "09.zarr" "10.zarr" "11.zarr")

for local_zarr_name in "${zarr_names[@]}"; do
    srun --exclusive -N1 -n1 python scripts/s3_upload.py "$local_zarr_name" $FINAL_DIR --rotate-prefix &
done

wait
