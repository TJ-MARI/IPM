# 和 stable diffusion 里面有点不一样，uc 和 c 不能堆叠输入，classifier-free guidance要自己实现
import torch
from tqdm import tqdm


def expand_dims(v, dims):
    return v[(...,) + (None,) * (dims - 1)]


# Imagen 里面提出的每一步对x_0做操作的方法，还没有试过，估计用处不大
def dynamic_thresholding(x0, t):
    dims = x0.dim()
    p = 0.995
    s = torch.quantile(torch.abs(x0).reshape((x0.shape[0], -1)), p, dim=1)
    s = expand_dims(torch.maximum(s, 1 * torch.ones_like(s).to(s.device)), dims)
    x0 = torch.clamp(x0, -s, s) / s
    return x0


# sample 代码通过测试
@torch.no_grad()
def ddim_sample(z_T, sampler, guidance_scale, c, uc, device):
    inters = [z_T.clone()]
    z_t = z_T.clone()
    # 如果 ddim 的总步数取 100，那这个反转的 list 就是[991, 981, 971,...,1], 长度为 100
    steps = list(sampler.ddim_timesteps)
    steps.reverse()
    # 总觉得原来的实现有点不严谨，但应该不妨事，纯噪声时，对应的 step 应该是 999，但这里是 991
    steps_prev = steps[1:] + [0]
    for idx, (step, step_prev) in tqdm(enumerate(zip(steps, steps_prev)), desc="DDIM Sampling"):
        z_0_pred, z_t = ddim_sample_step(z_t, sampler, step, step_prev, guidance_scale, c, uc, device)
        inters.append(z_t)
    return z_0_pred, inters


@torch.no_grad()
def ddim_sample_step(z_t, sampler, step, step_prev, guidance_scale, c, uc, device, rt_noise_pred=False, ctrl=None):
    # 注意：ddim 论文中所写的 alpha 就是 alphas_cumprod，它的符号和 ddpm 不太一样
    # ddim sampler 中保存着完整的 ddpm schduler，alphas_cumprod 是一个长度为 1000 的 tensor，从 0.9999 到 一个 ~0 的极小值，其索引就是 ddpm 的时间步
    # 注意，当 step_prev = 0 时，证明采到了最后一步，
    alpha_cumprod = torch.full((z_t.shape[0], 1, 1, 1), sampler.alphas_cumprod[step], device=device)
    alpha_cumprod_prev = torch.full((z_t.shape[0], 1, 1, 1), sampler.alphas_cumprod[step_prev], device=device)

    t = torch.full((z_t.shape[0],), step, device=device, dtype=torch.long)
    model_t = sampler.model.apply_model(z_t, t, c, ctrl)
    model_uncond = sampler.model.apply_model(z_t, t, uc, ctrl)
    noise_pred = model_uncond + guidance_scale * (model_t - model_uncond)

    # 这里的命名方式完全遵照了 DDIM 文章的式 12
    z_0_pred = (z_t - (1 - alpha_cumprod).sqrt() * noise_pred) / alpha_cumprod.sqrt()
    direction_pointing_to_xt = (1 - alpha_cumprod_prev).sqrt() * noise_pred
    z_prev = alpha_cumprod_prev.sqrt() * z_0_pred + direction_pointing_to_xt
    if rt_noise_pred:
        return z_0_pred, z_prev, noise_pred
    else:
        return z_0_pred, z_prev


@torch.no_grad()
def ddim_inverse(z_0, sampler, guidance_scale, c, uc, device, rt_z_0_pred=False):
    # 第一个元素到底是z_0还是z_1
    # 一开始的噪声分量非常微小，改了和没改没差别，先不纠结，就当是z_1
    inters = [z_0.clone()]
    # Reversed timesteps <<<<<<<<<<<<<<<<<<<<
    # 这个实现里的 timesteps，用的还是 ddpm 的编号
    # 如果 ddim 的总步数取 100，那这个 list 就是[1,11,21,31.....991]
    # 变量原来的顺序就是这样，不用我们再去反转
    inverse_steps = list(sampler.ddim_timesteps)
    z_t = z_0.clone()
    z_0 = [z_0]
    for idx, (step, step_next) in tqdm(enumerate(zip(inverse_steps[:-1], inverse_steps[1:])), desc="DDIM Inverse"):
        z_t = ddim_inverse_step(z_t, sampler, step, step_next, guidance_scale, c, uc, device, rt_z_0_pred=rt_z_0_pred)
        if isinstance(z_t, tuple):
            z_t, z_0_pred = z_t
            z_0.append(z_0_pred)
        inters.append(z_t)

    # inters.reverse()
    # 返回的z_t列表，对应的时间步分别是[1,11,21,31.....991]
    return z_0, inters


@torch.no_grad()
def ddim_inverse_step(z_t, sampler, step, front_step, guidance_scale, c, uc, device, rt_z_0_pred=False):
    alpha_cumprod = torch.full((z_t.shape[0], 1, 1, 1), sampler.alphas_cumprod[step], device=device)
    alpha_cumprod_front = torch.full((z_t.shape[0], 1, 1, 1), sampler.alphas_cumprod[front_step], device=device)

    ###
    t = torch.full((z_t.shape[0],), step, device=device, dtype=torch.long)
    model_t = sampler.model.apply_model(z_t, t, c)
    model_uncond = sampler.model.apply_model(z_t, t, uc)
    noise_pred = model_uncond + guidance_scale * (model_t - model_uncond)
    ###

    # Inverted update step (re-arranging the update step to get x(t) (new latents) as a function of x(t-1) (current latents)
    z_next = (z_t - (1 - alpha_cumprod).sqrt() * noise_pred) * (alpha_cumprod_front.sqrt() / alpha_cumprod.sqrt()) + \
              (1 - alpha_cumprod_front).sqrt() * noise_pred
    if not rt_z_0_pred:
        return z_next  # z_(t+1)
    else:
        z_0_pred = (1 / alpha_cumprod.sqrt()) * z_t - ( (1 - alpha_cumprod_front).sqrt() / alpha_cumprod.sqrt()) * noise_pred
        return (z_next, z_0_pred)


@torch.no_grad()
def fg_q_sample(sampler, z_0, step, device):
    noise = torch.randn_like(z_0)
    alphas_cumprod = torch.full((z_0.shape[0], 1, 1, 1), sampler.alphas_cumprod[step], device=device)
    z_t = torch.sqrt(alphas_cumprod) * z_0 + torch.sqrt(1 - alphas_cumprod) * noise
    return z_t


@torch.no_grad()
def fg_q_sample_hacked(sampler, z_0, step, noise_pred, device):
    alphas_cumprod = torch.full((z_0.shape[0], 1, 1, 1), sampler.alphas_cumprod[step], device=device)
    z_t = torch.sqrt(alphas_cumprod) * z_0 + torch.sqrt(1 - alphas_cumprod) * noise_pred
    return z_t


# for Repaint
@torch.no_grad()
def diffusion_one_step(sampler, z_t, step, device):
    noise = torch.randn_like(z_t)
    beta = torch.full((z_t.shape[0], 1, 1, 1), sampler.betas[step + 1], device=device)
    z_prev_one_step = torch.sqrt(1-beta) * z_t + torch.sqrt(beta)*noise
    return z_prev_one_step