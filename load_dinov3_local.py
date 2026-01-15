import torch
try:
    from dinov3.hub import backbones as dinov3_backbones
except ModuleNotFoundError as e:
    raise ModuleNotFoundError(
        "Missing dependency: dinov3\n"
        "Please install it with:\n"
        "  pip install \"dinov3 @ git+https://github.com/facebookresearch/dinov3.git\"\n"
    ) from e
import os  # 引入os模块来检查文件是否存在

def load_dinov3_from_local(
        model_name: str = "dinov3_vitl16",
        weights_path: str = "/home/user11/pycharm/fintune_dinov3/dinov3-seismic/finetune_dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"
):
    # 检查权重文件是否存在
    if not os.path.exists(weights_path):
        print(f"错误: 权重文件未找到，请检查路径: {weights_path}")
        return None

    print(f"1. 正在构建模型结构: {model_name}...")
    # 根据名称构建空的模型结构
    try:
        model = dinov3_backbones.__dict__[model_name](pretrained=False)##不需要从网络上下载预训练权重
    except KeyError:
        print(f"错误: 模型名称 '{model_name}' 在 dinov3.hub.backbones 中未找到。")
        print(f"可用模型包括: {', '.join([name for name in dinov3_backbones.__dict__ if name.startswith('dinov3')])}")
        return None
    try:
        print(f"2. 正在从 '{weights_path}' 加载权重...")
        # 使用torch.load加载本地权重文件
        state_dict = torch.load(weights_path, map_location="cpu")

        # 将加载的权重载入到模型中
        print("3. 正在将权重加载到模型中（非严格模式）...")
        incompatible_keys = model.load_state_dict(state_dict, strict=False)

        # 打印出被忽略的键，让我们确认操作是正确的
        print(f"  > 被成功忽略的意外键 (Unexpected keys): {incompatible_keys.unexpected_keys}")
        # 打印出模型中存在但权重文件中没有的键（通常为空）
        print(f"  > 模型中缺失的键 (Missing keys): {incompatible_keys.missing_keys}")
        print("4. 权重加载成功！")
        return model

    except Exception as e:
        print(f"加载权重时发生错误: {e}")
        return None


if __name__ == '__main__':


    # 权重文件的真实路径
    my_weights_path = "/home/user11/pycharm/fintune_dinov3/dinov3-seismic/finetune_dinov3/dinov3_vitl16_pretrain_sat493m-eadcf0ff.pth"

    dinov3_model = load_dinov3_from_local(
        model_name="dinov3_vitl16",
        weights_path=my_weights_path
    )

    if dinov3_model:
        # 将模型设置为评估模式
        dinov3_model.eval()
        print("\n模型已成功加载并设置为评估模式。")

        # 创建一个随机输入进行测试
        try:
            dummy_input = torch.randn(1, 3, 224, 224)
            with torch.no_grad():
                # 使用 get_intermediate_layers 获取最后一层的特征
                # n=1 表示只取最后一层
                # return_class_token=True 表示同时返回CLS和Patch Token
                features_dict = dinov3_model.get_intermediate_layers(
                    dummy_input, n=1, return_class_token=True
                )

                # 输出是一个元组，第一个元素是Patch Token，第二个是CLS Token
                patch_tokens, cls_token = features_dict[0]

            print("\n模型前向传播测试通过！")
            print(f"CLS Token (全局特征) 的形状: {cls_token.shape}")
            print(f"Patch Tokens (局部特征) 的形状: {patch_tokens.shape}")

            # 验证一下Patch的数量
            # 对于 224x224 输入和 16x16 patch size: (224/16) * (224/16) = 14 * 14 = 196
            num_patches = (224 // 16) ** 2
            print(f"输入尺寸 224x224, Patch尺寸 16x16, 预期Patch数量: {num_patches}")
            assert patch_tokens.shape[1] == num_patches

        except Exception as e:
            print(f"模型测试时发生错误: {e}")