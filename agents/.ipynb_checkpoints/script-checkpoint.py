import torch, os

def compare_models(model_path1, model_path2):
    """比较两个模型参数是否完全相同"""
    state_dict1 = torch.load(model_path1)
    state_dict2 = torch.load(model_path2)
    
    # 检查键是否相同
    keys1 = set(state_dict1.keys())
    keys2 = set(state_dict2.keys())
    
    if keys1 != keys2:
        print("❌ 参数键不相同")
        print(f"只在第一个文件中的键: {keys1 - keys2}")
        print(f"只在第二个文件中的键: {keys2 - keys1}")
        return False
    
    # 检查每个参数值是否相同
    all_equal = True
    for key in keys1:
        param1 = state_dict1[key]
        param2 = state_dict2[key]
        
        if not torch.equal(param1, param2):
            print(f"❌ 参数 {key} 不相同")
            print(f"  形状: {param1.shape}")
            print(f"  第一个文件均值: {param1.mean().item():.6f}")
            print(f"  第二个文件均值: {param2.mean().item():.6f}")
            print(f"  最大差异: {torch.max(torch.abs(param1 - param2)).item():.6f}")
            all_equal = False
        else:
            print(f"✅ 参数 {key} 相同")
    
    return all_equal

current_file = os.path.abspath(__file__)
project_root = os.path.dirname(os.path.dirname(current_file))
# 使用
path1 = backbone_path = os.path.join(
            project_root, 'result/tune_and_exp/CNN_uwave/ACIL_BN_Oct-02-11-03-37/backbone_pretrained_params_BN.pt')
path2 = backbone_path = os.path.join(
            project_root, 'result/tune_and_exp/CNN_uwave/ACIL_BN_Oct-02-11-03-37/backbone_base_training_params_BN.pt')

if compare_models(path1, path2):
    print("🎉 两个模型参数完全相同！")
else:
    print("⚠️ 两个模型参数有差异")