##########################################main_config.py##############################################
#!/bin/bash
# 设置时间戳
timestamp=$(date "+%Y%m%d_%H%M%S")
# 创建日志目录
mkdir -p logs
# 设置日志文件路径
log_file="../logs/main_config_${timestamp}.log"

# 运行Python脚本并记录所有输出到日志文件
{
    echo "==== 开始运行: $(date) ===="
    # 使用 nohup 运行并将输出重定向到日志文件
    nohup python /home/liujiali/Documents/gitLib/TSCIL/main_config.py >> "$log_file" 2>&1
    # 获取退出状态
    exit_status=$?
    echo "==== 运行结束: $(date) ===="
    echo "退出状态: $exit_status"
} >> "$log_file" 2>&1