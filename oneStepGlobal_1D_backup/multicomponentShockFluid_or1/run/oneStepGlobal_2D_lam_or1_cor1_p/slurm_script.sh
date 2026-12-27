#!/bin/bash
#SBATCH --job-name=detonation
#SBATCH --nodes=1
#SBATCH --ntasks=8
#SBATCH --cpus-per-task=1
#SBATCH --exclude=hilbert
#SBATCH --nodelist=euler,landau,poisson
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.err

# Load OpenFOAM
module load openfoam/14

# Print job information
echo "Running on node: $(hostname)"
echo "Number of CPUs: $SLURM_NTASKS"
echo "Working directory: $(pwd)"
echo "Start time: $(date)"

# Run OpenFOAM case
./Allrun-parallel

echo "Finished at: $(date)"
