import numpy as np
from scipy.optimize import minimize
import re

def quaternion_to_rotation_matrix(qw, qx, qy, qz):
    """Convert quaternion to rotation matrix."""
    R = np.array([
        [1 - 2*(qy**2 + qz**2), 2*(qx*qy - qw*qz), 2*(qx*qz + qw*qy)],
        [2*(qx*qy + qw*qz), 1 - 2*(qx**2 + qz**2), 2*(qy*qz - qw*qx)],
        [2*(qx*qz - qw*qy), 2*(qy*qz + qw*qx), 1 - 2*(qx**2 + qy**2)]
    ])
    return R

def project_point_simple_radial(P_world, R, T, f, cx, cy, k):
    """
    Project 3D point to 2D image coordinates using SIMPLE_RADIAL model.
    
    Args:
        P_world: 3D point in world coordinates (3,)
        R: Rotation matrix (3x3)
        T: Translation vector (3,)
        f: Focal length
        cx, cy: Principal point
        k: Radial distortion coefficient
    
    Returns:
        u, v: 2D image coordinates
    """
    # Transform to camera coordinates
    P_cam = R @ P_world + T
    
    # Check if point is in front of camera
    if P_cam[2] <= 0:
        return None, None
    
    # Normalize
    x = P_cam[0] / P_cam[2]
    y = P_cam[1] / P_cam[2]
    
    # Apply radial distortion
    r2 = x*x + y*y
    x_dist = x * (1 + k * r2)
    y_dist = y * (1 + k * r2)
    
    # Project to image
    u = f * x_dist + cx
    v = f * y_dist + cy
    
    return u, v

def reprojection_error(T, R, P_world_list, uv_observed_list, camera_params):
    """
    Calculate total reprojection error for given translation.
    
    Args:
        T: Translation vector (3,)
        R: Rotation matrix (3x3) - fixed
        P_world_list: List of 3D points in world coordinates
        uv_observed_list: List of observed 2D points (u, v)
        camera_params: (f, cx, cy, k) camera intrinsics
    
    Returns:
        Total squared reprojection error
    """
    f, cx, cy, k = camera_params
    total_error = 0.0
    
    for P_world, uv_obs in zip(P_world_list, uv_observed_list):
        u_proj, v_proj = project_point_simple_radial(P_world, R, T, f, cx, cy, k)
        
        if u_proj is None or v_proj is None:
            # Point behind camera - large penalty
            total_error += 1e6
            continue
        
        # Squared reprojection error
        error = (uv_obs[0] - u_proj)**2 + (uv_obs[1] - v_proj)**2
        total_error += error
    
    return total_error

def objective_with_magnitude_penalty(T, R, P_world_list, uv_observed_list, camera_params, lambda_mag=0.1):
    """
    Objective function: reprojection error + penalty for translation magnitude.
    
    Args:
        lambda_mag: Weight for magnitude penalty (higher = more penalty on magnitude)
    """
    error = reprojection_error(T, R, P_world_list, uv_observed_list, camera_params)
    magnitude_penalty = lambda_mag * np.linalg.norm(T)**2
    return error + magnitude_penalty

def parse_colmap_data():
    """Parse COLMAP text files."""
    # Parse cameras
    cameras = {}
    with open('cameras.txt', 'r') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split()
            cam_id = int(parts[0])
            model = parts[1]
            width = int(parts[2])
            height = int(parts[3])
            params = [float(p) for p in parts[4:]]
            cameras[cam_id] = {
                'model': model,
                'width': width,
                'height': height,
                'params': params
            }
    
    # Parse images
    images = {}
    with open('images.txt', 'r') as f:
        lines = f.readlines()
        i = 0
        while i < len(lines):
            line = lines[i].strip()
            if line.startswith('#') or not line:
                i += 1
                continue
            
            # First line: pose
            parts = line.split()
            img_id = int(parts[0])
            qw, qx, qy, qz = float(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])
            tx, ty, tz = float(parts[5]), float(parts[6]), float(parts[7])
            cam_id = int(parts[8])
            name = parts[9]
            
            # Convert quaternion to rotation matrix
            R = quaternion_to_rotation_matrix(qw, qx, qy, qz)
            T = np.array([tx, ty, tz])
            
            # Second line: 2D points
            i += 1
            if i < len(lines):
                points_line = lines[i].strip()
                points2d = []
                parts2d = points_line.split()
                for j in range(0, len(parts2d), 3):
                    if j + 2 < len(parts2d):
                        u = float(parts2d[j])
                        v = float(parts2d[j+1])
                        point3d_id = int(parts2d[j+2])
                        points2d.append((u, v, point3d_id))
            
            images[img_id] = {
                'R': R,
                'T': T,
                'camera_id': cam_id,
                'name': name,
                'points2d': points2d
            }
            i += 1
    
    # Parse 3D points
    points3d = {}
    with open('points3D.txt', 'r') as f:
        for line in f:
            if line.startswith('#') or not line.strip():
                continue
            parts = line.strip().split()
            point_id = int(parts[0])
            x, y, z = float(parts[1]), float(parts[2]), float(parts[3])
            r, g, b = int(parts[4]), int(parts[5]), int(parts[6])
            error = float(parts[7])
            
            # Parse track
            track = []
            for j in range(8, len(parts), 2):
                if j + 1 < len(parts):
                    img_id = int(parts[j])
                    point2d_idx = int(parts[j+1])
                    track.append((img_id, point2d_idx))
            
            points3d[point_id] = {
                'xyz': np.array([x, y, z]),
                'rgb': (r, g, b),
                'error': error,
                'track': track
            }
    
    return cameras, images, points3d

def get_common_points(image1_id, image2_id, images, points3d):
    """
    Get 3D points and their 2D observations that are visible in both images.
    
    Returns:
        points3d_list: List of 3D points
        uv1_list: List of 2D observations in image1
        uv2_list: List of 2D observations in image2
    """
    img1 = images[image1_id]
    img2 = images[image2_id]
    
    # Find common 3D points
    points1_dict = {point3d_id: (u, v) for u, v, point3d_id in img1['points2d'] if point3d_id > 0}
    points2_dict = {point3d_id: (u, v) for u, v, point3d_id in img2['points2d'] if point3d_id > 0}
    
    common_point_ids = set(points1_dict.keys()) & set(points2_dict.keys())
    
    points3d_list = []
    uv1_list = []
    uv2_list = []
    
    for point_id in common_point_ids:
        if point_id in points3d:
            points3d_list.append(points3d[point_id]['xyz'])
            uv1_list.append(points1_dict[point_id])
            uv2_list.append(points2_dict[point_id])
    
    return points3d_list, uv1_list, uv2_list

def optimize_translation_min_magnitude(image1_id, image2_id, optimize_image=1, max_error_threshold=None, lambda_mag=0.1):
    """
    Optimize translation to minimize magnitude while keeping reprojection error acceptable.
    
    Args:
        image1_id: First image ID
        image2_id: Second image ID
        optimize_image: Which image to optimize (1 or 2)
        max_error_threshold: Maximum allowed mean reprojection error per point (None = no constraint)
        lambda_mag: Weight for magnitude penalty in objective function
    
    Returns:
        Optimized translation vector
    """
    print(f"Loading COLMAP data...")
    cameras, images, points3d = parse_colmap_data()
    
    print(f"Finding common 3D points between image {image1_id} and {image2_id}...")
    P_world_list, uv1_list, uv2_list = get_common_points(image1_id, image2_id, images, points3d)
    
    print(f"Found {len(P_world_list)} common 3D points")
    
    if len(P_world_list) == 0:
        print("No common points found!")
        return None
    
    # Select which image to optimize
    if optimize_image == 1:
        img = images[image1_id]
        uv_obs_list = uv1_list
        img_name = f"image {image1_id}"
    else:
        img = images[image2_id]
        uv_obs_list = uv2_list
        img_name = f"image {image2_id}"
    
    R = img['R']
    T_initial = img['T'].copy()
    cam_id = img['camera_id']
    camera_params = cameras[cam_id]['params']
    
    # For SIMPLE_RADIAL: [f, cx, cy, k]
    f, cx, cy, k = camera_params[0], camera_params[1], camera_params[2], camera_params[3]
    
    print(f"\nOptimizing translation for {img_name} ({img['name']})")
    print(f"Initial T: {T_initial}")
    print(f"Initial T magnitude: {np.linalg.norm(T_initial):.6f}")
    
    # Calculate initial error
    initial_error = reprojection_error(T_initial, R, P_world_list, uv_obs_list, (f, cx, cy, k))
    initial_mean_error = initial_error / len(P_world_list)
    print(f"Initial reprojection error: {initial_error:.6f}")
    print(f"Initial mean error per point: {initial_mean_error:.6f}")
    
    # Optimize with magnitude penalty
    print(f"\nOptimizing (minimizing magnitude with reprojection error constraint)...")
    
    if max_error_threshold is not None:
        # Constrained optimization: minimize magnitude subject to error constraint
        def objective(T):
            return np.linalg.norm(T)**2
        
        def constraint_error(T):
            error = reprojection_error(T, R, P_world_list, uv_obs_list, (f, cx, cy, k))
            mean_error = error / len(P_world_list)
            return max_error_threshold - mean_error  # Constraint: mean_error <= max_error_threshold
        
        constraints = {'type': 'ineq', 'fun': constraint_error}
        
        result = minimize(
            objective,
            T_initial,
            method='SLSQP',
            constraints=constraints,
            options={'maxiter': 1000, 'ftol': 1e-6}
        )
    else:
        # Unconstrained: minimize error + magnitude penalty
        result = minimize(
            objective_with_magnitude_penalty,
            T_initial,
            args=(R, P_world_list, uv_obs_list, (f, cx, cy, k), lambda_mag),
            method='BFGS',
            options={'maxiter': 1000, 'gtol': 1e-6}
        )
    
    T_optimized = result.x
    
    # Calculate final error
    final_error = reprojection_error(T_optimized, R, P_world_list, uv_obs_list, (f, cx, cy, k))
    final_mean_error = final_error / len(P_world_list)
    
    print(f"\nOptimization Results:")
    print(f"Optimized T: {T_optimized}")
    print(f"Optimized T magnitude: {np.linalg.norm(T_optimized):.6f}")
    print(f"Magnitude change: {np.linalg.norm(T_optimized) - np.linalg.norm(T_initial):.6f}")
    print(f"Final reprojection error: {final_error:.6f}")
    print(f"Final mean error per point: {final_mean_error:.6f}")
    print(f"Error change: {final_error - initial_error:.6f}")
    print(f"Optimization success: {result.success}")
    
    return T_optimized, result

if __name__ == "__main__":
    # Example: optimize translation to minimize magnitude for image pair
    image1_id = 1
    image2_id = 2
    optimize_image = 1  # Optimize image 1
    
    # Option 1: Minimize magnitude with error penalty
    print("=" * 60)
    print("Method 1: Minimize magnitude with error penalty")
    print("=" * 60)
    T_opt1, result1 = optimize_translation_min_magnitude(
        image1_id, image2_id, optimize_image, 
        max_error_threshold=None,  # No hard constraint
        lambda_mag=0.1  # Weight for magnitude penalty
    )
    
    # Option 2: Minimize magnitude subject to error constraint
    print("\n" + "=" * 60)
    print("Method 2: Minimize magnitude with error constraint")
    print("=" * 60)
    T_opt2, result2 = optimize_translation_min_magnitude(
        image1_id, image2_id, optimize_image,
        max_error_threshold=1.0,  # Maximum mean error per point
        lambda_mag=0.1
    )
    
    if T_opt1 is not None:
        print(f"\nMethod 1 - Optimized translation: {T_opt1}")
        print(f"Method 1 - Translation magnitude: {np.linalg.norm(T_opt1):.6f}")
    
    if T_opt2 is not None:
        print(f"\nMethod 2 - Optimized translation: {T_opt2}")
        print(f"Method 2 - Translation magnitude: {np.linalg.norm(T_opt2):.6f}")

