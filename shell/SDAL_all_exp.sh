##########################################SDAL_all_exp.sh##############################################
#!/bin/bash
timestamp=$(date "+%Y%m%d_%H%M%S")
# 创建日志目录
mkdir -p logs
# 设置日志文件路径
log_file="logs/SDAL_all_exp_${timestamp}.log"

# 运行Python脚本并记录日志
echo "==== 开始运行: $(date) ====" >> $log_file
export CUDA_VISIBLE_DEVICES=6;
python main_tune.py --data uwave --encoder CNN  --agent SDAL --norm BN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data uwave --encoder CNN  --agent SDAL --norm LN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data dailysports --encoder CNN  --agent SDAL --norm BN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data dailysports --encoder CNN  --agent SDAL --norm LN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data har --encoder CNN  --agent SDAL --norm BN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data har --encoder CNN  --agent SDAL --norm LN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data wisdm --encoder CNN  --agent SDAL --norm BN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data wisdm --encoder CNN  --agent SDAL --norm LN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data grabmyo --encoder CNN  --agent SDAL --norm BN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data grabmyo --encoder CNN  --agent SDAL --norm LN --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data InsectWingbeat --encoder CNN  --agent SDAL --norm BN --GPU --earlystop >> "$log_file" 2>&1 & wait
python main_tune.py --data InsectWingbeat --encoder CNN  --agent SDAL --norm LN --GPU --earlystop >> "$log_file" 2>&1 & wait
echo "==== 运行结束: $(date) ====" >> $log_file