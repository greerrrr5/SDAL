import numpy as np
from types import SimpleNamespace
from models.base import setup_model
from agents.utils.name_match import agents, agents_replay
from experiment.exp import offline_train_eval
from utils.stream import IncrementalTaskStream, get_cls_order
from utils.utils import seed_fixer, check_ram_usage, save_pickle
from utils.metrics import compute_performance, compute_performance_offline
import time
import os
from experiment.tune_config import config_generic, config_model, config_cl, set_dropout, modify_config_accordingly
from functools import partial
from ray import tune, air
import torch
import copy
from utils.utils import load_pickle
import pickle

def adjust_config_for_ablation(args, config_cl):
    if not args.inc:
        config_cl['inchannel_scale'] = 0
    if not args.xc:
        config_cl['xchannel_scale'] = 0
    if not args.feat:
        config_cl['feat_scale'] = 0
    if not args.freq:
        config_cl['k_freq'] = 0
    if args.linear:
        args.head = 'Linear'
    if args.aug:
        config_cl['augment_batch'] = True
    if args.no_feat_freq:
        config_cl['regularize_freq_on_feat'] = False

def tune_cl_agent_on_val_tasks(config, args, cls_order):
    Acc_across_runs = []
    for run in range(args.runs_val):
        args.run_id = run
        start = time.time()
        
        # ToDo: Remember to change back to val
        task_stream = IncrementalTaskStream(data=args.data, scenario=args.scenario, cls_order=cls_order, split='exp')
        task_stream = IncrementalTaskStream(data=args.data, scenario=args.scenario, cls_order=cls_order, split='val')
        load_subject = True if 'Sub' in args.agent else False
        task_stream.setup(load_subject=load_subject)
        
        # Qz: Integrate tuning config into args
        run_args = SimpleNamespace(**config['generic'], **config['model'], **config['agent'], **vars(args))
        model = setup_model(run_args)
        agent = agents[run_args.agent](model=model, args=run_args)
        
        for task in task_stream.tasks:
            agent.learn_task(task)
            agent.evaluate(task_stream)

        end = time.time()
        print("-- Run_val {} | {} sec -- Test Acc: {} -- ".format(run, end - start,
                                                                  np.around(agent.Acc_tasks['test'][-1], decimals=2),
                                                                ))
        # Select the best params using test set
        Acc_across_runs.append(agent.Acc_tasks['test'])

        os.remove(agent.ckpt_path)  # delete the ckpt to clear the disk memory
        if args.agent == 'GR':
            os.remove(agent.ckpt_path_g)
        del model  # Clean up GPU memory
        del agent
        torch.cuda.empty_cache()

    Acc_across_runs = np.array(Acc_across_runs)
    end_avg_acc, end_avg_fgt, avg_cur_acc, _, _ = compute_performance(Acc_across_runs)

    return {'end_avg_acc': end_avg_acc[0],
            'end_avg_fgt': end_avg_fgt[0],
            'avg_cur_acc': avg_cur_acc[0],
            'Acc_across_runs': Acc_across_runs}


def tune_offline_on_val_tasks(config, args, cls_order):
    # ############### Runs Loop ###############
    Acc_across_runs = []

    for run in range(args.runs_val):
        args.run_id = run
        start = time.time()

        # Qz: Integrate tuning config into args
        run_args = SimpleNamespace(**config['generic'], **config['model'], **config['agent'], **vars(args))
        task_stream = IncrementalTaskStream(data=args.data, scenario=args.scenario, cls_order=cls_order, split='val')
        val_acc, test_acc = offline_train_eval(task_stream, run, run_args)
        end = time.time()

        print("-- Run_val {} | {} sec -- Test Acc: {} -- ".format(run, end - start, np.around(test_acc, decimals=2)))
        Acc_across_runs.append(test_acc)

    # ################## mean and CI over runs ##################
    Acc_across_runs = np.array(Acc_across_runs)
    test_offline_acc = compute_performance_offline(Acc_across_runs)
    return {'offline_acc': test_offline_acc[0]}


def tune_hyperparams_on_val_tasks(args, cls_order, config_generic={}, config_model={}, config_cl={}):
    # Modify the config according to dataset and agent
    args, config_generic, config_model, config_cl = modify_config_accordingly(args, config_generic, config_model, config_cl)

    if args.ablation:
        adjust_config_for_ablation(args, config_cl[args.agent])

    config = {'generic': config_generic,
              'model': config_model[args.encoder],
              'agent': config_cl.get(args.agent, {})}

    # Qz: Allocate the resource for each trial
    # resources = {'cpu': 4, 'gpu': 1} if args.device == 'cuda' else {'cpu': 1}
    # if args.data == 'uwave':
    #     resources = {'cpu': 8, 'gpu': 0.5} if args.device == 'cuda' else {'cpu': 1}
    resources = {'cpu': 8, 'gpu': 0.5} if args.device == 'cuda' else {'cpu': 1}
    if args.agent == 'Offline':
        reporter = tune.CLIReporter(metric_columns=['offline_acc'])
        trainable_with_resources = tune.with_resources(partial(tune_offline_on_val_tasks,
                                                               args=args,
                                                               cls_order=cls_order),
                                                       resources=resources)
    else:
        reporter = tune.CLIReporter(metric_columns=['end_avg_acc', 'end_avg_fgt'])
        trainable_with_resources = tune.with_resources(partial(tune_cl_agent_on_val_tasks,
                                                               args=args,
                                                               cls_order=cls_order),
                                                       resources=resources)

    tuner = tune.Tuner(trainable_with_resources,
                       param_space=config,
                       tune_config=tune.TuneConfig(
                           num_samples=1,
                           trial_name_creator=lambda t: f'{t.trial_id}',
                           chdir_to_trial_dir=True),

                       run_config=air.RunConfig(
                           name=f'{args.encoder}_{args.norm}_{args.agent}',  # Experiment name
                           local_dir=f"./result/ray_tune_results/{args.scenario}/{args.data}",
                           progress_reporter=reporter,
                           verbose=1)
                       )
    results = tuner.fit()

    if args.agent == 'Offline':
        best_trial = results.get_best_result(metric='offline_acc', mode='max', scope='last')
    else:
        best_trial = results.get_best_result(metric='end_avg_acc', mode='max', scope='last')

    print(f'Best trial config: {best_trial.config}')
    print(f'Best trial metrics: {best_trial.metrics}')

    best_params = best_trial.config
    best_params = dict(best_params['model'], **best_params['agent'], **best_params['generic'])
    return best_params

def load_config_without_tune(args, cls_order, config_generic={}, config_model={}, config_cl={}):
    args, config_generic, config_model, config_cl = modify_config_accordingly(args, config_generic, config_model, config_cl)
    
    config = {'generic': config_generic,
              'model': config_model[args.encoder],
              'agent': config_cl.get(args.agent, {})}

    best_params = {
        **config['model'], **config['agent'], **config['generic']
    }
    return best_params


def tune_and_experiment_multiple_runs(args):
    # 初始化：记录多次运行的验证集和测试集准确率
    Acc_multiple_run_valid = []
    Acc_multiple_run_test = []
    Best_params = []

    # 记录实验起始时间
    start = time.time()
    # 若选择的agent是“Inversion”，强制开启参数重用（只调一次参）
    if args.agent in ['Inversion']:
        args.reuse_best = True

    # ############### Runs Loop ################
    # ========== 多次实验循环 ==========
    for run in range(args.runs):
        run_start = time.time()# 每次 run 的计时起点
        args.run_id = run# 当前 run 的编号
        tsne_path = args.exp_path + '/tsne_r{}_'.format(run)# 当前 run 的 tsne 保存路径
        seed_fixer(args.seed + run)# 固定种子以保证可重复性

        # Set the class order for this run
        # 设置每次 run 的类别顺序
        cls_order = get_cls_order(args.data, args.fix_order)
        print('\n ######## Run {}, cls_order :{} ########'.format(run, cls_order))

        # 下列算法不进行调参
        if args.agent in ['SDAL', 'DSAL', 'AnaCP', 'KAC', 'ACIL','RDAL','Rocket','MiniRocket','SDAL_spectral']:
            args.en_ray = False
        
        # Tune on the val tasks
        # 如果固定顺序或重用最优参数，只在第一次 run 时调参
        if args.en_ray:
            # Tune on the val tasks
            # 如果固定顺序或重用最优参数，只在第一次 run 时调参
            if (args.fix_order or args.reuse_best) and run > 0:  # if class order is fixed, only tune params in the first run
                pass# 不再重复调参
            else:
                tune_args = args # 复制参数用于调参 
                tune_args.tune = True# 表示当前为调参阶段
                tune_args.stream_split = 'val'# 使用验证集进行调参
                # 调参函数，返回最优参数字典
                best_params = tune_hyperparams_on_val_tasks(tune_args, cls_order, config_generic, config_model, config_cl)
                Best_params.append(best_params)# 保存本次 run 的最优参数
        else:
            tune_args = args # 复制参数用于调参 
            best_params = load_config_without_tune(tune_args, cls_order, config_generic, config_model, config_cl)
            Best_params.append(best_params)
 
        exp_args = SimpleNamespace(**vars(args), **best_params)        
        exp_args.tune = False
        exp_args.verbose = True  # Print the loss during training
        exp_args.stream_split = 'exp'
        print(exp_args)

        # 构建任务流对象（含训练、验证、测试任务）
        task_stream = IncrementalTaskStream(data=args.data, scenario=args.scenario, cls_order=cls_order, split='exp')

        if args.agent == 'Offline':
            # 若为离线训练，直接训练整个任务流并评估
            val_acc, test_acc = offline_train_eval(task_stream, run, exp_args)
            # Save offline acc of this run
            Acc_multiple_run_valid.append(val_acc)# 保存验证准确率
            Acc_multiple_run_test.append(test_acc)# 保存测试准确率

        else:
            # Setup
            # 若为在线增量学习方法（如ER、GEM等）
            load_subject = True if 'Sub' in args.agent else False # 特定模型是否需要 subject 信息
            task_stream.setup(load_subject=load_subject)# 预加载数据
            model = setup_model(exp_args)# 构建模型
            agent = agents[args.agent](model=model, args=exp_args)# 初始化 agent
            # Task Loop: Train & evaluate for each task.
            # ===== 任务循环：逐任务训练和评估 =====
            # 从 utils 中导入不同数据集的任务数设定
            from utils.setup_elements import n_tasks_exp
            n_tasks_exp = n_tasks_exp[args.data]  
            for i in range(n_tasks_exp):
                task = task_stream.tasks[i]# 获取当前任务
                if args.agent in ['AnaCP']:
                    agent.learn_task(task,task_stream)
                else:
                    agent.learn_task(task)# 学习当前任务
                agent.evaluate(task_stream, path=tsne_path)  # TSNE path # 评估当前模型（可视化用）
                # Plot CF matrix after finishing the final task.
                # 若为最后一个任务，绘制混淆矩阵
                if i+1 == n_tasks_exp and args.cf_matrix:
                    cf_matrix_path = args.exp_path + '/cf{}'.format(run)
                    agent.plot_cf_matrix(path=cf_matrix_path, classes=np.arange(task_stream.n_classes))

            # Save Acc of this run
            # 保存当前 run 的准确率结果
            Acc_multiple_run_valid.append(agent.Acc_tasks['valid'])
            Acc_multiple_run_test.append(agent.Acc_tasks['test'])

        # 打印当前 run 的运行时间
        run_over = time.time()
        print('\n Finish Run {}: total {} sec'.format(run, run_over - run_start))
        # 清理显存，准备下一个 run
        torch.cuda.empty_cache()

    end = time.time()
    print('\n All runs finish. Total running time: {} sec'.format(end - start))
    
    # ################## Val: mean and CI over runs ##################
    # ========== 验证集评估（平均与置信区间） ==========
    print('Valid Set:')
    Acc_multiple_run_valid = np.array(Acc_multiple_run_valid)
    if args.agent == 'Offline':
        acc = compute_performance_offline(Acc_multiple_run_valid)
        print('---- Offline Accuracy with 95% CI is {} ----'.format(np.around(acc, decimals=2)))
    else:
        avg_end_acc, avg_end_fgt, avg_cur_acc, avg_acc, avg_bwtp = compute_performance(Acc_multiple_run_valid)
        print(' Avg_End_Acc {} Avg_End_Fgt {} Avg_Cur_Acc {} Avg_Acc {} Avg_Bwtp {} \n'
              .format(np.around(avg_end_acc, decimals=2), np.around(avg_end_fgt, decimals=2),
                      np.around(avg_cur_acc, decimals=2), np.around(avg_acc, decimals=2),
                      np.around(avg_bwtp, decimals=2)))

    # ################## Test: mean and CI over runs ##################
    # ========== 测试集评估（平均与置信区间） ==========
    print('Test Set:')
    Acc_multiple_run_test = np.array(Acc_multiple_run_test)

    if args.agent == 'Offline':
        acc = compute_performance_offline(Acc_multiple_run_test)
        print('---- Offline Accuracy with 95% CI is {} ----'.format(np.around(acc, decimals=2)))
    else:
        avg_end_acc, avg_end_fgt, avg_cur_acc, avg_acc, avg_bwtp = compute_performance(Acc_multiple_run_test)
        print('Avg_End_Acc {} Avg_End_Fgt {} Avg_Cur_Acc {} Avg_Acc {} Avg_Bwtp {}'
              .format(np.around(avg_end_acc, decimals=2), np.around(avg_end_fgt, decimals=2),
                      np.around(avg_cur_acc, decimals=2), np.around(avg_acc, decimals=2),
                      np.around(avg_bwtp, decimals=2)))

    # Save the results
    result = {}
    result['time'] = end - start# 总运行时间
    result['acc_array_val'] = Acc_multiple_run_valid# 所有验证集准确率
    result['acc_array_test'] = Acc_multiple_run_test# 所有测试集准确率
    result['ram'] = check_ram_usage()# 内存使用情况
    result['best_params'] = Best_params# 所有 run 的最佳参数
    save_path = args.exp_path + '/result.pkl'# 保存路径
    save_pickle(result, save_path)# 保存结果为 pickle 文件

