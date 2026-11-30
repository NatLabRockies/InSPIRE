#!/bin/bash
#SBATCH --output=scripts/logs/agrivolt-irr-correct-v1.3-%x-%j.out
#SBATCH --error=scripts/logs/agrivolt-irr-correct-v1.3-%x-%j.err
#SBATCH --time=36:00:00
#SBATCH --partition=shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=33
#SBATCH --mem=192G
#SBATCH --account=inspire
#SBATCH --mail-user=kate.doubleday@nlr.gov
#SBATCH --mail-type=ALL

set -euo pipefail

# Copy v1.2/final-backup -> v1.3 (bash; do not modify v1.2), then correct arrays.
SRC="${SRC:-/projects/inspire/PySAM-MAPS/v1.2/final-backup}"
DST="${DST:-/scratch/kdoubled/PySAM-MAPS/v1.3}"
# geospatial produces the irradiance dataset; render is maps-only
export INSPIRE_AGRIVOLT_CONDA_ENV="${INSPIRE_AGRIVOLT_CONDA_ENV:-/projects/inspire/envs/geospatial}"

source scripts/_env_utils.sh
ENV_NAME="$(get_inspire_agrivolt_conda_env)"

mkdir -p scripts/logs
mkdir -p "$DST"

echo "Copying zarrs from $SRC to $DST"
for conf in 01 02 03 04 05 06 07 08 09 10 11; do
    src_zarr="$SRC/${conf}.zarr"
    dst_zarr="$DST/${conf}.zarr"
    if [[ ! -d "$src_zarr" ]]; then
        echo "ERROR: missing source zarr: $src_zarr" >&2
        exit 1
    fi
    if [[ -e "$dst_zarr" ]]; then
        echo "ERROR: destination already exists (refusing to overwrite): $dst_zarr" >&2
        exit 1
    fi
    echo "cp -a $src_zarr -> $dst_zarr"
    cp -a "$src_zarr" "$dst_zarr"
    echo "Adding write permissions to $dst_zarr"
    chmod -R ug+w "$dst_zarr"
done
echo "Copy complete"

module load anaconda3
source activate "$ENV_NAME"
echo "environment activated"

echo "calling correct_v1_3_final.py --dst $DST"
srun python scripts/correct_v1_3_final.py --dst "$DST"
