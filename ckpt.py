import torch


def print_ckpt_state_dict(ckpt_path):
    """
    读取PyTorch ckpt文件并打印其state_dict

    Args:
        ckpt_path (str): ckpt文件的路径（如 './model.ckpt'）
    """
    try:
        # 加载ckpt文件（torch.load会自动解析文件中的字典结构）
        ckpt = torch.load(ckpt_path, map_location='cpu')  # map_location='cpu'避免显卡依赖

        # 处理两种常见的ckpt格式：
        # 1. ckpt直接是state_dict（如手动保存torch.save(model.state_dict(), ...)）
        # 2. ckpt是嵌套字典，包含'state_dict'/'model'等键（如Lightning、训练框架保存的ckpt）
        if 'state_dict' in ckpt:
            state_dict = ckpt['state_dict']
        elif 'model' in ckpt:
            state_dict = ckpt['model']
        else:
            state_dict = ckpt  # 直接是state_dict的情况

        # 打印state_dict的基本信息和具体内容
        print(f"✅ 成功加载ckpt文件：{ckpt_path}")
        print(f"📊 state_dict包含 {len(state_dict)} 个参数项\n")

        # 遍历打印每个参数的键名和形状（只打印形状不打印具体数值，避免输出过长）
        for key, value in state_dict.items():
            print(f"参数名: {key:<50}")

    except FileNotFoundError:
        print(f"❌ 错误：找不到文件 {ckpt_path}，请检查路径是否正确")
    except Exception as e:
        print(f"❌ 读取失败：{str(e)}")


# ------------------- 运行示例 -------------------
if __name__ == "__main__":
    # 替换成你的ckpt文件路径
    # CKPT_PATH = "D:\\IPM\\IPM_record\\ipm-v2-unet_800\\lightning_logs\\version_2\\checkpoints\\epoch=74-step=599999.ckpt"
    # CKPT_PATH = "D:\IPM\IPM_record\ipm_ldm_v21_ini.ckpt"
    CKPT_PATH = "./ckpt/IPM.ckpt"

    print_ckpt_state_dict(CKPT_PATH)