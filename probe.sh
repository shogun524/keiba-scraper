# 12/10: 予測の更新がどこで 403 になるか
pip install -q pandas pyarrow lightgbm lhafile > /dev/null 2>&1
cd .. && timeout 600 python scripts/predict_day.py 2026-12-10 out_probe --fetch > probe/predict_log.txt 2>&1; echo "exit $?" >> probe/predict_log.txt
