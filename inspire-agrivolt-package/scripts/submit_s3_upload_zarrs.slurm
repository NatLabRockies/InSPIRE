#!/bin/bash
#SBATCH --output=scripts/logs/agrivolt-irr-deploy-%x-%j.out
#SBATCH --error=scripts/logs/agrivolt-irr-deploy-%x-%j.err
#SBATCH --time=15:00:00
#SBATCH --partition=shared
#SBATCH --nodes=8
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

zarr_names=("01.zarr" "02.zarr" "03.zarr" "04.zarr" "05.zarr" "06.zarr" "07.zarr" "08.zarr" "09.zarr" "10.zarr" "11.zarr")

for local_zarr_name in "${zarr_names[@]}"; do
    srun --exclusive -N1 -n1 python scripts/s3_upload.py "$local_zarr_name" $FINAL_DIR --rotate-prefix &
done

wait
