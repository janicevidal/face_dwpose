import torch

def modify_weight_keys(pretrained_weights_path, output_path):
    """
    修改预训练权重文件中的键名，将特定前缀的键进行重命名
    
    参数:
        pretrained_weights_path: 预训练权重文件路径
        output_path: 修改后保存的文件路径
    """
    # 加载预训练权重
    pretrained_weights = torch.load(pretrained_weights_path)['state_dict']
    
    # 保存修改后的权重
    torch.save(pretrained_weights, output_path)
    print(f"修改后的权重已保存到: {output_path}")

# 使用示例
if __name__ == "__main__":
    
    # input_path = "/home/zhangxiaoshuai/Pretrained/starpose_t_256.pth"
    # output_path = "/home/zhangxiaoshuai/Pretrained/starpose_t_256_modify.pth"
    
    # input_path = "/home/zhangxiaoshuai/Pretrained/starpose_t_384.pth"
    # output_path = "/home/zhangxiaoshuai/Pretrained/starpose_t_384_modify.pth"
    
    # input_path = "/home/zhangxiaoshuai/Pretrained/starpose_s_256.pth"
    # output_path = "/home/zhangxiaoshuai/Pretrained/starpose_s_256_modify.pth"
    
    input_path = "/home/zhangxiaoshuai/Pretrained/starpose_m_256.pth"
    output_path = "/home/zhangxiaoshuai/Pretrained/starpose_m_256_modify.pth"
    
    # 执行修改
    modify_weight_keys(input_path, output_path)