# 12/11 夕: 更新が止まった原因
pip install -q pandas pyarrow lightgbm lhafile > /dev/null 2>&1
cd .. && timeout 900 python scripts/predict_day.py 2026-12-11 out_probe --fetch > probe/predict_log2.txt 2>&1; echo "exit $?" >> probe/predict_log2.txt
