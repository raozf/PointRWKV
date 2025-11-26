import torch
import torch.nn as nn
import math
def generate_rotation_x_matrix(theta):
    # Wrap theta in a tensor if it is not already one
    if not isinstance(theta, torch.Tensor):
        theta = torch.tensor(theta, dtype=torch.float32)
    mat = torch.eye(3, dtype=torch.float32)
    mat[1, 1] = torch.cos(theta)
    mat[1, 2] = -torch.sin(theta)
    mat[2, 1] = torch.sin(theta)
    mat[2, 2] = torch.cos(theta)
    return mat

def generate_rotation_y_matrix(theta):
    if not isinstance(theta, torch.Tensor):
        theta = torch.tensor(theta, dtype=torch.float32)
    mat = torch.eye(3, dtype=torch.float32)
    mat[0, 0] = torch.cos(theta)
    mat[0, 2] = torch.sin(theta)
    mat[2, 0] = -torch.sin(theta)
    mat[2, 2] = torch.cos(theta)
    return mat

def generate_rotation_z_matrix(theta):
    if not isinstance(theta, torch.Tensor):
        theta = torch.tensor(theta, dtype=torch.float32)
    mat = torch.eye(3, dtype=torch.float32)
    mat[0, 0] = torch.cos(theta)
    mat[0, 1] = -torch.sin(theta)
    mat[1, 0] = torch.sin(theta)
    mat[1, 1] = torch.cos(theta)
    return mat

def generate_random_rotation_matrix(angle1=0, angle2=180):
    thetax = torch.rand(1).item() * math.pi * angle2 / 180.0
    thetay = torch.rand(1).item() * math.pi * angle2 / 180.0
    thetaz = torch.rand(1).item() * math.pi * angle2 / 180.0
    matx = generate_rotation_x_matrix(thetax)
    maty = generate_rotation_y_matrix(thetay)
    matz = generate_rotation_z_matrix(thetaz)
    return torch.matmul(matx, torch.matmul(maty, matz))

R = generate_random_rotation_matrix()  # 这是一个PyTorch Tensor

def batch_transform(batch_pc, batch_R, batch_t=None):
    """
    Transform point clouds using batched rotation matrices and translation vectors.
    
    :param batch_pc: shape=(B, N, 3), batch of point clouds
    :param batch_R: shape=(B, 3, 3), batch of rotation matrices
    :param batch_t: shape=(B, 3), batch of translation vectors
    :return: shape(B, N, 3), transformed point clouds
    """
    # Ensure all tensors are on the same device, move to the device of batch_pc
    device = batch_pc.device
    batch_R = batch_R.to(device)
    if batch_t is not None:
        batch_t = batch_t.to(device)

    transformed_pc = torch.matmul(batch_pc, batch_R)
    if batch_t is not None:
        transformed_pc += batch_t.unsqueeze(1)
    return transformed_pc
def square_dists(points1, points2):
    '''
    Calculate square dists between two group points
    :param points1: shape=(B, N, C)
    :param points2: shape=(B, M, C)
    :return:
    '''
    B, N, C = points1.shape
    _, M, _ = points2.shape
    dists = torch.sum(torch.pow(points1, 2), dim=-1).view(B, N, 1) + \
            torch.sum(torch.pow(points2, 2), dim=-1).view(B, 1, M)
    dists -= 2 * torch.matmul(points1, points2.permute(0, 2, 1))
    #dists = torch.where(dists < 0, torch.ones_like(dists) * 1e-7, dists) # Very Important for dist = 0.
    return dists.float()

def fps(xyz, M):
    '''
    Sample M points from points according to farthest point sampling (FPS) algorithm.
    :param xyz: shape=(B, N, 3)
    :return: inds: shape=(B, M)
    '''
    device = xyz.device
    B, N, C = xyz.shape
    centroids = torch.zeros(size=(B, M), dtype=torch.long).to(device)
    dists = torch.ones(B, N).to(device) * 1e10
    inds = torch.randint(0, N, size=(B, ), dtype=torch.long).to(device)
    batchlists = torch.arange(0, B, dtype=torch.long).to(device)
    for i in range(M):
        centroids[:, i] = inds
        cur_point = xyz[batchlists, inds, :] # (B, 3)
        cur_dist = torch.squeeze(square_dists(torch.unsqueeze(cur_point, 1), xyz), dim=1)
        dists[cur_dist < dists] = cur_dist[cur_dist < dists]
        inds = torch.max(dists, dim=1)[1]
    return centroids

def gather_points(points, inds):
    '''
    :param points: shape=(B, N, C)
    :param inds: shape=(B, M) or shape=(B, M, K)
    :return: sampling points: shape=(B, M, C) or shape=(B, M, K, C)
    '''
    device = points.device
    B, N, C = points.shape
    inds_shape = list(inds.shape)
    inds_shape[1:] = [1] * len(inds_shape[1:])
    repeat_shape = list(inds.shape)
    repeat_shape[0] = 1
    batchlists = torch.arange(0, B, dtype=torch.long).to(device).reshape(inds_shape).repeat(repeat_shape)
    return points[batchlists, inds, :]


def ball_query(xyz, new_xyz, radius, K, rt_density=False):
    '''
    :param xyz: shape=(B, N, 3)
    :param new_xyz: shape=(B, M, 3)
    :param radius: int
    :param K: int, an upper limit samples
    :return: shape=(B, M, K)
    '''
    device = xyz.device
    B, N, C = xyz.shape
    M = new_xyz.shape[1]
    grouped_inds = torch.arange(0, N, dtype=torch.long).to(device).view(1, 1, N).repeat(B, M, 1)
    dists = square_dists(new_xyz, xyz)
    grouped_inds[dists > radius ** 2] = N
    if rt_density:
        density = torch.sum(grouped_inds < N, dim=-1)
        density = density / N
    grouped_inds = torch.sort(grouped_inds, dim=-1)[0][:, :, :K]
    grouped_min_inds = grouped_inds[:, :, 0:1].repeat(1, 1, K)
    grouped_inds[grouped_inds == N] = grouped_min_inds[grouped_inds == N]
    if rt_density:
        return grouped_inds, density
    return grouped_inds

def sample_and_group(xyz, points, M, radius, K, use_xyz=True, rt_density=False):
    '''
    :param xyz: shape=(B, N, 3)
    :param points: shape=(B, N, C)
    :param M: int
    :param radius:float
    :param K: int
    :param use_xyz: bool, if True concat XYZ with local point features, otherwise just use point features
    :return: new_xyz, shape=(B, M, 3); new_points, shape=(B, M, K, C+3);
             group_inds, shape=(B, M, K); grouped_xyz, shape=(B, M, K, 3)
    '''
    if M < 0:
        new_xyz = xyz
    else:
        new_xyz = gather_points(xyz, fps(xyz, M))                                        #M大于0，使用FPS（Farthest Point Sampling）算法从输入点云xyz中选择M个点作为新的中心点；如果M小于0，则不进行下采样，new_xyz就是输入的xyz 
    if rt_density:
        grouped_inds, density = ball_query(xyz, new_xyz, radius, K,
                                           rt_density=True)
    else:
        grouped_inds = ball_query(xyz, new_xyz, radius, K, rt_density=False)
    grouped_xyz = gather_points(xyz, grouped_inds)                                       #grouped_xyz, shape=(B, M, K, 3), new_xyz的邻居点
    
    grouped_xyz1 = grouped_xyz -  torch.unsqueeze(new_xyz, 2).repeat(1, 1, K, 1)         #对于每个中心点，计算其邻居点相对于它的偏移量
    squared_offset = torch.sum(grouped_xyz1 ** 2, dim=-1, keepdim=True)                  
    norms = torch.sqrt(squared_offset)                                                   #计算二范数

    combined = torch.cat((grouped_xyz1, norms), dim=-1)                                  # 连接偏移量和二范数

    if points is not None:                                                               # normal信息，计算PPF特征
        grouped_points = gather_points(points, grouped_inds)
        if use_xyz:
            new_points = torch.cat((combined.float(), grouped_points.float()), dim=-1)
        else:
            new_points = grouped_points
    else:
        new_points = grouped_xyz1
    if rt_density:
        return new_xyz, new_points, grouped_inds, grouped_xyz1, density
    return new_xyz, new_points, grouped_inds, grouped_xyz1, grouped_xyz


def angle(v1: torch.Tensor, v2: torch.Tensor):
    """Compute angle between 2 vectors

    For robustness, we use the same formulation as in PPFNet, i.e.
        angle(v1, v2) = atan2(cross(v1, v2), dot(v1, v2)).
    This handles the case where one of the vectors is 0.0, since torch.atan2(0.0, 0.0)=0.0

    Args:
        v1: (B, *, 3)
        v2: (B, *, 3)

    Returns:

    """
    cross_prod = torch.stack([v1[..., 1] * v2[..., 2] - v1[..., 2] * v2[..., 1],
                              v1[..., 2] * v2[..., 0] - v1[..., 0] * v2[..., 2],
                              v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]], dim=-1)
    cross_prod_norm = torch.norm(cross_prod, dim=-1)
    dot_prod = torch.sum(v1 * v2, dim=-1)

    return torch.atan2(cross_prod_norm, dot_prod)
# sys.setrecursionlimit(18000)  # 设置新的递归深度限制
def compute_normals_torch(points, k=6):
    normals = []
    B, N, D = points.shape  # B: batch size, N: number of points, D: dimension of points (应为3)
    
    # 找到最近的k个邻居
    distances = torch.cdist(points, points)  # 计算距离矩阵
    indices = torch.topk(distances, k, largest=False, dim=2).indices  # 获取k个最近邻居的索引

    for i in range(B):
        k_neighbors = points[i, indices[i]]  # 对于每个批次, 使用索引提取k个最近邻居
        # 使用PCA得到主方向
        mean_neighbors = k_neighbors.mean(dim=1, keepdim=True)  # 计算每组邻居的均值
        k_neighbors_centered = k_neighbors - mean_neighbors  # 中心化
        cov_matrix = k_neighbors_centered.transpose(1, 2) @ k_neighbors_centered  # 计算协方差矩阵
        _, _, v = torch.svd(cov_matrix)  # 进行SVD分解
        normal = v[:, :, -1]  # 最小奇异值对应的奇异向量
        normals.append(normal)
    
    return torch.stack(normals, dim=0)
def compute_ppf_torch(points, normals, k):
    B, C, N = points.shape  # Assuming points shape is [B, C, N]

    # Expand points and normals for pairwise computation
    p1 = points.unsqueeze(2).expand(-1, -1, N, -1)
    p2 = points.unsqueeze(3).expand(-1, -1, -1, N)
    n1 = normals.unsqueeze(2).expand(-1, -1, N, -1)
    n2 = normals.unsqueeze(3).expand(-1, -1, -1, N)

    # Compute vector from p1 to p2 and its norm
    vectors = p2 - p1
    distances = torch.norm(vectors, dim=1)
    unit_vectors = vectors / distances.unsqueeze(1)  # Normalize vectors

    # Compute angles using dot product
    alpha = torch.acos(torch.clamp(torch.einsum('bcij,bcij->bij', (n1, unit_vectors)), -1.0, 1.0))
    beta = torch.acos(torch.clamp(torch.einsum('bcij,bcij->bij', (n2, -unit_vectors)), -1.0, 1.0))
    gamma = torch.acos(torch.clamp(torch.einsum('bcij,bcij->bij', (n1, n2)), -1.0, 1.0))

    # Concatenate the PPFs and reshape to get top k PPFs for each point
    ppfs = torch.stack([distances, alpha, beta, gamma], dim=-1)
    topk_distances, indices = distances.topk(k, dim=-1, largest=False, sorted=True)
    ppf_topk = torch.gather(ppfs, 2, indices.unsqueeze(-1).expand(-1, -1, -1, 4))

    return ppf_topk  # Output shape [B, N, k, 4]
def pca(data, k=3):
    """
    Perform PCA on the given tensor to reduce its dimensionality.
    
    Parameters:
    data (torch.Tensor): Input tensor of shape (B, C, N)
    k (int): Number of principal components to keep
    
    Returns:
    torch.Tensor: Tensor of shape (B, k, N) after PCA reduction
    """
    B, C, N = data.shape
    result = torch.zeros(B, k, N, dtype=data.dtype, device=data.device)
    
    for b in range(B):
        # 数据中心化
        X = data[b]  # Shape (C, N)
        mean = X.mean(dim=1, keepdim=True)
        X_centered = X - mean
        
        # 计算协方差矩阵
        cov_matrix = X_centered @ X_centered.transpose(0, 1) / (N - 1)
        
        # 特征分解
        eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix, UPLO='U')
        
        # 取最大的k个特征值对应的特征向量
        topk_eigenvectors = eigenvectors[:, -k:]
        
        # 将数据投影到顶部k个特征向量
        projected_data = topk_eigenvectors.transpose(0, 1) @ X_centered  # Shape (k, N)
        result[b] = projected_data
    
    return result
class PPFFeatue(nn.Module):
    def __init__(self, radius = 0.25, K = 32):
        super(PPFFeatue, self).__init__()
        self.radius = radius
        self.K = K
        self.local_feature_fused = nn.Sequential(nn.Conv2d(7, 128, kernel_size=1, bias=False),
                                   nn.BatchNorm2d(128),
                                   nn.LeakyReLU(negative_slope=0.2))
    def forward(self, feature, xyz):
        new_xyz, new_points, grouped_inds, grouped_xyz1,grouped_xyz = \
            sample_and_group(xyz=xyz,
                             points=feature,
                             M=-1,
                             radius=self.radius,
                             K=self.K)
        nr_d = angle(feature[:, :, None, :], grouped_xyz1)
        ni_d = angle(new_points[..., 4:], grouped_xyz1)
        nr_ni = angle(feature[:, :, None, :], new_points[..., 4:])
        d_norm = torch.norm(grouped_xyz, dim=-1)
        ppf_feat = torch.stack([nr_d, ni_d, nr_ni,d_norm], dim=-1) # (B, N, K, 3)
        xyz = torch.unsqueeze(xyz, dim=2).repeat(1, 1, self.K, 1)
        new_points = torch.cat([xyz , ppf_feat], dim=-1)
        feature_local = new_points.permute(0, 3, 2, 1).contiguous() # (B, C1 + 3, K, M)
        ppf = self.local_feature_fused(feature_local)
        ppf = ppf.max(dim=2, keepdim=False)[0]
        return ppf
    

def rotate_points(points, angle, axis):
    """旋转点云"""
    device = points.device  # 获取输入点的设备
    angle_radians = torch.tensor(angle * torch.pi / 180, dtype=torch.float32, device=device)  # 确保angle_radians在正确的设备上
    c, s = torch.cos(angle_radians), torch.sin(angle_radians)

    if axis == 'x':
        rotation_matrix = torch.tensor([[1, 0, 0],
                                        [0, c, -s],
                                        [0, s, c]], dtype=torch.float32, device=device)
    elif axis == 'y':
        rotation_matrix = torch.tensor([[c, 0, s],
                                        [0, 1, 0],
                                        [-s, 0, c]], dtype=torch.float32, device=device)
    elif axis == 'z':
        rotation_matrix = torch.tensor([[c, -s, 0],
                                        [s, c, 0],
                                        [0, 0, 1]], dtype=torch.float32, device=device)
    else:
        raise ValueError("Axis must be 'x', 'y', or 'z'")
    
    return torch.matmul(points, rotation_matrix)

def scale_points(points, scale_factor):
    """缩放点云"""
    return points * scale_factor

def translate_points(points, offset):
    """平移点云"""
    return points + offset

def compute_morton_code(x, y, z):
    """计算三维莫顿码。假设x, y, z已经归一化到[0, 1]区间。"""
    x = (x * 1023).int()
    y = (y * 1023).int()
    z = (z * 1023).int()

    result = torch.zeros_like(x, device=x.device)
    for i in range(10):
        result |= (x & (1 << i)) << (2 * i)
        result |= (y & (1 << i)) << (2 * i + 1)
        result |= (z & (1 << i)) << (2 * i + 2)
    return result

def sort_points_by_morton(tensor):
    B, N, _ = tensor.shape
    sorted_x = torch.zeros_like(tensor)

    for i in range(B):
        points = tensor[i]
        min_vals = points.min(0, keepdim=True).values
        max_vals = points.max(0, keepdim=True).values
        points_normalized = (points - min_vals) / (max_vals - min_vals)

        x, y, z = points_normalized[:, 0], points_normalized[:, 1], points_normalized[:, 2]
        morton_codes = compute_morton_code(x, y, z)
        sorted_indices = morton_codes.argsort()
        sorted_x[i] = points[sorted_indices]
    return sorted_x

def sort_points_by_morton1(tensor):
    B, N, _ = tensor.shape
    sorted_indices_all = torch.zeros((B, N), dtype=torch.long, device=tensor.device)

    for i in range(B):
        points = tensor[i]
        min_vals = points.min(0, keepdim=True).values
        max_vals = points.max(0, keepdim=True).values
        points_normalized = (points - min_vals) / (max_vals - min_vals)

        x, y, z = points_normalized[:, 0], points_normalized[:, 1], points_normalized[:, 2]
        morton_codes = compute_morton_code(x, y, z)
        sorted_indices = morton_codes.argsort()
        sorted_indices_all[i] = sorted_indices

    return sorted_indices_all

# 主逻辑
def sort_feature_and_points(feature, x):
    """
    使用 Morton 排序对 feature 进行排序，并使用排序索引对 x 进行排序。

    Args:
        feature: (B, N, 3) 特征点
        x: (B, N, 3) 点云数据

    Returns:
        sorted_x: (B, N, 3) 按照 feature 的 Morton 排序后的点云
        sorted_feature: (B, N, 3) 按 Morton 排序后的 feature
    """
    # 计算 feature 的排序索引
    sorted_indices = sort_points_by_morton1(feature)

    # 根据排序索引对 x 和 feature 进行排序
    B, N, _ = x.shape
    sorted_x = torch.zeros_like(x)
    sorted_feature = torch.zeros_like(feature)

    for i in range(B):
        sorted_x[i] = x[i, sorted_indices[i]]
        sorted_feature[i] = feature[i, sorted_indices[i]]
    return sorted_x


def process_point_cloud(tensor, scale_factor, offset):
    """点云的整体处理流程"""
    rotated = batch_transform(tensor, R)
    scaled = scale_points(rotated, scale_factor)
    translated = translate_points(scaled, offset)
    sorted_tensor = sort_points_by_morton(translated)
    return sorted_tensor
