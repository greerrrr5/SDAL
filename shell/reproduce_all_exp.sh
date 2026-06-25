##########################################reproduce_all_exp.sh###############################################!/bin/bash
timestamp=$(date "+%Y%m%d_%H%M%S")
# 创建日志目录
mkdir -p logs
# 设置日志文件路径
log_file="logs/reproduce_all_exp_${timestamp}.log"
# 运行Python脚本并记录日志
echo "==== 开始运行: $(date) ====" >> $log_file
export CUDA_VISIBLE_DEVICES=7;
###########################################################################################################
# python main_tune.py --data dailysports --encoder CNN  --agent SFT --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent SFT --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Offline --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Offline --norm LN >> "$log_file" 2>&1 & wait
# # Regularization
# python main_tune.py --data dailysports --encoder CNN  --agent SI --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent SI --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent EWC --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent EWC --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent LwF --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent LwF --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent MAS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent MAS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent DT2W --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent DT2W --norm LN >> "$log_file" 2>&1 & wait
# # Replay
# python main_tune.py --data dailysports --encoder CNN  --agent ER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent ER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent DER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent DER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Herding --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Herding --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent ASER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent ASER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent CLOPS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent CLOPS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent FastICARL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent FastICARL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent GR --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent GR --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent ER_Sub --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent ER_Sub --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Inversion --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Inversion --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Mnemonics --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent Mnemonics --norm LN >> "$log_file" 2>&1 & wait
# # Analytic
# python main_tune.py --data dailysports --encoder CNN  --agent AnaCP --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent AnaCP --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent DSAL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent DSAL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent ACIL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data dailysports --encoder CNN  --agent ACIL --norm LN >> "$log_file" 2>&1 & wait
# ###########################################################################################################
# python main_tune.py --data uwave --encoder CNN  --agent SFT --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent SFT --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Offline --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Offline --norm LN >> "$log_file" 2>&1 & wait
# # Regularization
# python main_tune.py --data uwave --encoder CNN  --agent SI --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent SI --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent LwF --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent LwF --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent MAS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent MAS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent DT2W --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent DT2W --norm LN >> "$log_file" 2>&1 & wait
# # Replay
# python main_tune.py --data uwave --encoder CNN  --agent ER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent ER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent DER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent DER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Herding --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Herding --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent ASER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent ASER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent CLOPS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent CLOPS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent FastICARL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent FastICARL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent GR --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent GR --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent ER_Sub --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent ER_Sub --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Inversion --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Inversion --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Mnemonics --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent Mnemonics --norm LN >> "$log_file" 2>&1 & wait
# # Analytic
# python main_tune.py --data uwave --encoder CNN  --agent AnaCP --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent AnaCP --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent DSAL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent DSAL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent ACIL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data uwave --encoder CNN  --agent ACIL --norm LN >> "$log_file" 2>&1 & wait
# ############################################################################################################

# python main_tune.py --data har --encoder CNN  --agent SFT --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent SFT --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Offline --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Offline --norm LN >> "$log_file" 2>&1 & wait
# # Regularization
# python main_tune.py --data har --encoder CNN  --agent SI --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent SI --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent EWC --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent EWC --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent LwF --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent LwF --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent MAS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent MAS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent DT2W --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent DT2W --norm LN >> "$log_file" 2>&1 & wait
# # Replay
# python main_tune.py --data har --encoder CNN  --agent ER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent ER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent DER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent DER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Herding --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Herding --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent ASER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent ASER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent CLOPS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent CLOPS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent FastICARL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent FastICARL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent GR --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent GR --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent ER_Sub --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent ER_Sub --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Inversion --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Inversion --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Mnemonics --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent Mnemonics --norm LN >> "$log_file" 2>&1 & wait
# # Analytic
# python main_tune.py --data har --encoder CNN  --agent AnaCP --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent AnaCP --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent DSAL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent DSAL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent ACIL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data har --encoder CNN  --agent ACIL --norm LN >> "$log_file" 2>&1 & wait
# ############################################################################################################

# python main_tune.py --data wisdm --encoder CNN  --agent SFT --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent SFT --norm LN >> "$log_file" 2>&1 & wait
python main_tune.py --data wisdm --encoder CNN  --agent Offline --norm BN >> "$log_file" 2>&1 & wait
python main_tune.py --data wisdm --encoder CNN  --agent Offline --norm LN >> "$log_file" 2>&1 & wait
# # Regularization
# python main_tune.py --data wisdm --encoder CNN  --agent SI --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent SI --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent EWC --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent EWC --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent LwF --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent LwF --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent MAS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent MAS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent DT2W --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent DT2W --norm LN >> "$log_file" 2>&1 & wait
# # Replay
# python main_tune.py --data wisdm --encoder CNN  --agent ER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent ER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent DER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent DER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent Herding --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent Herding --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent ASER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent ASER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent CLOPS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent CLOPS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent FastICARL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent FastICARL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent GR --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent GR --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent ER_Sub --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent ER_Sub --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent Inversion --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent Inversion --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent Mnemonics --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent Mnemonics --norm LN >> "$log_file" 2>&1 & wait
# # Analytic
# python main_tune.py --data wisdm --encoder CNN  --agent AnaCP --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent AnaCP --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent DSAL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent DSAL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent ACIL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data wisdm --encoder CNN  --agent ACIL --norm LN >> "$log_file" 2>&1 & wait
# ############################################################################################################

# ############################################################################################################
# python main_tune.py --data grabmyo --encoder CNN  --agent SFT --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent SFT --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Offline --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Offline --norm LN >> "$log_file" 2>&1 & wait
# # Regularization
# python main_tune.py --data grabmyo --encoder CNN  --agent SI --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent SI --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent EWC --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent EWC --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent LwF --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent LwF --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent MAS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent MAS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent DT2W --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent DT2W --norm LN >> "$log_file" 2>&1 & wait
# # Replay
# python main_tune.py --data grabmyo --encoder CNN  --agent ER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent ER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent DER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent DER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Herding --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Herding --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent ASER --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent ASER --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent CLOPS --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent CLOPS --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent FastICARL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent FastICARL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent GR --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent GR --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent ER_Sub --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent ER_Sub --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Inversion --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Inversion --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Mnemonics --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent Mnemonics --norm LN >> "$log_file" 2>&1 & wait
# # Analytic
# python main_tune.py --data grabmyo --encoder CNN  --agent AnaCP --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent AnaCP --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent DSAL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent DSAL --norm LN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent ACIL --norm BN >> "$log_file" 2>&1 & wait
# python main_tune.py --data grabmyo --encoder CNN  --agent ACIL --norm LN >> "$log_file" 2>&1 & wait
# ############################################################################################################
echo "==== 运行结束: $(date) ====" >> $log_file