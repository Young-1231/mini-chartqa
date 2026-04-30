set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

wget -c --tries=20 --timeout=120 --progress=dot:giga -O ChartQA.zip "https://hf-mirror.com/datasets/ReFocus/ReFocus_Data/resolve/main/images/ChartQA.zip?download=true"
unzip -oq ChartQA.zip
unzip -oq train_chartqa_vcot.zip
python preprocess.py
