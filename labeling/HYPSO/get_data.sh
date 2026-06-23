#!/bin/bash
#
# Batch-generate soft labels for HYPSO-1 scenes.
#
# Usage:
#   1. Uncomment the scene paths you want in the active DATASETS=( ... ) array below.
#   2. (Optional) Uncomment the wget block to download raw scenes first.
#   3. Run: ./get_data.sh
#
# For each scene it activates the conda env and runs get_labels.py; scenes that
# fail (e.g. missing files) are skipped with a warning.

set -e



DATASETS=(
# "/image61N5E/image61N5E_2025-04-02T10-44-29Z"
# "/image61N5E/image61N5E_2025-04-05T10-30-01Z"
# "/image64N11E/image64N11E_2025-05-18T10-18-38Z"
# "/ingdalen/ingdalen_2023-06-16T11-05-31Z"
# "/ingdalen/ingdalen_2024-05-21T09-24-15Z"
# "/mjosa/mjosa_2023-06-24T10-33-59Z"
# "/mjosa/mjosa_2023-06-25T10-18-10Z"
# "/mjosa/mjosa_2024-06-25T10-04-06Z"
# "/mjosa/mjosa_2024-06-26T09-40-47Z"
# "/mjosa/mjosa_2024-07-20T09-35-02Z"
# "/mjosa/mjosa_2025-05-20T10-36-27Z"
# "/oslofjord/oslofjord_2025-06-16T10-22-53Z"
# "/oslofjord/oslofjord_2025-06-21T10-14-20Z"
# "/oslofjord/oslofjord_2025-07-10T10-13-10Z"
# "/oslofjord/oslofjord_2025-08-16T10-19-32Z"
# "/oslofjord/oslofjord_2025-08-23T10-13-13Z"
# "/oslofjord/oslofjord_2025-10-15T10-07-16Z"
 "mjosa/mjosa_2022-07-27T09-26-17Z"
# "/solbergstrand/solbergstrand_2024-07-08T09-39-39Z"
# "/mjosa/mjosa_2024-08-11T10-03-19Z"

)

# cd "$HOME/data/raw"

# for REMOTE_PATH in "${DATASETS[@]}"; do
#     SCENE_NAME="$REMOTE_PATH"
#     echo "========================================"
#     echo "Downloading: $SCENE_NAME"
#     echo "========================================"
#     wget -r -nH --cut-dirs=1 "http://129.241.2.147:8008/${REMOTE_PATH}"
# done

# --- go to project directory ---
cd "$HOME/Vision-Transformers-for-classification-of-HSI"

# Initialize conda for this shell
source "$HOME/miniconda3/etc/profile.d/conda.sh"

# Activate environment
conda activate hypso_env
cd "$HOME/Vision-Transformers-for-classification-of-HSI/Labeling"
# --- Process each dataset ---
for REMOTE_PATH in "${DATASETS[@]}"; do
    SCENE_NAME="$REMOTE_PATH"
    echo "========================================"
    echo "Processing: $SCENE_NAME"
    echo "========================================"
    
    if ! python get_labels.py --scene_name "$SCENE_NAME"; then
        echo "WARNING: Failed to process $SCENE_NAME (missing files?), skipping..."
        continue
    fi
done

echo "All datasets processed!"
