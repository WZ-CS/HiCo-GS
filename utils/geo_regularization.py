import torch
import torch.nn.functional as F


def compute_normal_consistency_loss(rendered_normal, depth_normal, alpha=None):
    """
    Compute L1 consistency loss between rendered normal (from gaussian covariance)
    and depth normal (from rendered depth via finite differences).
    
    Args:
        rendered_normal: (3, H, W) - normal from gaussian smallest axis, alpha-blended
        depth_normal:    (3, H, W) - normal derived from depth map
        alpha:           (1, H, W) - rendered alpha map for weighting (optional)
    
    Returns:
        scalar loss
    """
    # Normalize both normals
    rn = F.normalize(rendered_normal, dim=0, eps=1e-6)
    dn = F.normalize(depth_normal, dim=0, eps=1e-6)
    
    # L1 difference
    diff = (rn - dn).abs()  # (3, H, W)
    
    if alpha is not None:
        weight = alpha.detach().clamp(0, 1)
        loss = (diff * weight).sum() / (weight.sum() * 3 + 1e-6)
    else:
        loss = diff.mean()
    
    return loss


def compute_edge_aware_smooth_loss(target_map, rgb_image):
    """
    Edge-aware smoothness loss: penalize gradients in target_map
    except where RGB has strong edges.
    
    Args:
        target_map: (C, H, W) - map to smooth (normal or distance)
        rgb_image:  (3, H, W) - RGB image for edge detection
    
    Returns:
        scalar loss
    """
    # RGB gradients as edge weight
    rgb_grad_x = torch.abs(rgb_image[:, :, 1:] - rgb_image[:, :, :-1]).mean(dim=0, keepdim=True)
    rgb_grad_y = torch.abs(rgb_image[:, 1:, :] - rgb_image[:, :-1, :]).mean(dim=0, keepdim=True)
    
    # Edge weight: large RGB gradient -> allow discontinuity
    weight_x = torch.exp(-10.0 * rgb_grad_x)  # (1, H, W-1)
    weight_y = torch.exp(-10.0 * rgb_grad_y)  # (1, H-1, W)
    
    # Target gradients
    target_grad_x = (target_map[:, :, 1:] - target_map[:, :, :-1]).abs()
    target_grad_y = (target_map[:, 1:, :] - target_map[:, :-1, :]).abs()
    
    loss_x = (target_grad_x * weight_x).mean()
    loss_y = (target_grad_y * weight_y).mean()
    
    return loss_x + loss_y


def geometric_regularization(rendered_normal, depth_normal, rendered_distance, 
                              rendered_image, rendered_alpha,
                              lambda_nc=0.05, lambda_ns=0.01, lambda_ds=0.01):
    """
    Combined geometric regularization loss.
    
    Args:
        rendered_normal:   (3, H, W)  - normal from gaussian covariance alpha-blending
        depth_normal:      (3, H, W)  - normal from depth map finite differences
        rendered_distance: (1, H, W)  - rendered plane distance
        rendered_image:    (3, H, W)  - rendered RGB image (detached for edge detection)
        rendered_alpha:    (1, H, W)  - rendered alpha map
        lambda_nc: weight for normal consistency loss
        lambda_ns: weight for normal smoothness loss
        lambda_ds: weight for distance smoothness loss
    
    Returns:
        total_geo_loss: scalar tensor
        loss_dict: dict of individual loss components (for logging)
    """
    loss_dict = {}
    
    # 1. Normal consistency: rendered_normal vs depth_normal
    loss_nc = compute_normal_consistency_loss(rendered_normal, depth_normal, rendered_alpha)
    loss_dict['loss_normal_consistency'] = lambda_nc * loss_nc
    
    # 2. Normal smoothness (edge-aware)
    loss_ns = compute_edge_aware_smooth_loss(rendered_normal, rendered_image.detach())
    loss_dict['loss_normal_smooth'] = lambda_ns * loss_ns
    
    # 3. Distance smoothness (edge-aware)
    loss_ds = compute_edge_aware_smooth_loss(rendered_distance, rendered_image.detach())
    loss_dict['loss_dist_smooth'] = lambda_ds * loss_ds
    
    total_geo_loss = sum(loss_dict.values())
    loss_dict['loss_geo_total'] = total_geo_loss
    
    return total_geo_loss, loss_dict


def compute_batched_geo_loss(batched_image, batched_return_dict, batched_strategies, 
                              iteration, geo_loss_from_iter=0, geo_loss_warmup_iters=10000,
                              lambda_nc=0.05, lambda_ns=0.01, lambda_ds=0.01):
    """
    Compute geometric regularization loss over a batch of cameras.
    Only computes loss for cameras that are rendered locally (non-None return_dict).
    Uses linear warmup to avoid interfering with early RGB convergence.
    
    Args:
        batched_image:       list of rendered images (can be None)
        batched_return_dict: list of render result dicts (can have None fields)
        batched_strategies:  list of strategies (to check local rendering)
        iteration:           current training iteration
        geo_loss_from_iter:  iteration to start applying geo loss
        geo_loss_warmup_iters: number of iterations for linear warmup
        lambda_nc: base weight for normal consistency
        lambda_ns: base weight for normal smoothness
        lambda_ds: base weight for distance smoothness
    
    Returns:
        geo_loss: scalar tensor or None if no valid cameras
    """
    if iteration < geo_loss_from_iter:
        return None
    
    # Linear warmup
    warmup_progress = min((iteration - geo_loss_from_iter) / max(geo_loss_warmup_iters, 1.0), 1.0)
    cur_lambda_nc = lambda_nc * warmup_progress
    cur_lambda_ns = lambda_ns * warmup_progress
    cur_lambda_ds = lambda_ds * warmup_progress
    
    total_geo_loss = None
    valid_count = 0
    
    for cam_id in range(len(batched_return_dict)):
        return_dict = batched_return_dict[cam_id]
        image = batched_image[cam_id]
        
        # Skip cameras not rendered locally or with insufficient data
        if image is None or len(image.shape) == 0:
            continue
        if return_dict is None:
            continue
        if return_dict.get("rendered_normal") is None:
            continue
        if return_dict.get("depth_normal") is None:
            continue
        if return_dict.get("rendered_distance") is None:
            continue
        if return_dict.get("rendered_alpha") is None:
            continue
        
        rendered_normal = return_dict["rendered_normal"]
        depth_normal = return_dict["depth_normal"]
        rendered_distance = return_dict["rendered_distance"]
        rendered_alpha = return_dict["rendered_alpha"]
        
        # Validate tensor shapes
        if rendered_normal.dim() < 2 or depth_normal.dim() < 2:
            continue
        
        geo_loss_cam, _ = geometric_regularization(
            rendered_normal=rendered_normal,
            depth_normal=depth_normal,
            rendered_distance=rendered_distance,
            rendered_image=image,
            rendered_alpha=rendered_alpha,
            lambda_nc=cur_lambda_nc,
            lambda_ns=cur_lambda_ns,
            lambda_ds=cur_lambda_ds,
        )
        
        total_geo_loss = geo_loss_cam if total_geo_loss is None else total_geo_loss + geo_loss_cam
        valid_count += 1
    
    if total_geo_loss is None:
        return None
    
    return total_geo_loss / valid_count
