import numpy as np

def calculate_distances_and_correspondences(
        target, source,
        max_correspondance_distance):
    
    correspondances = []
    distances = []

    for source_index, source_point in enumerate(source):
        distance_to_target = np.linalg.norm(target - source_point, axis=1)
        nearest_target_index = np.argmin(distance_to_target)
        smallest_distance = distance_to_target[nearest_target_index]
        
        if smallest_distance < max_correspondance_distance:
            correspondances.append([source_index, nearest_target_index])
            distances.append(smallest_distance)
    
    if len(correspondances) == 0:
        raise ValueError(
            "No correspondences found. Consider increasing "
            "max_correspondence_distance."
        )

    return np.array(distances), np.array(correspondances) 

def calculate_best_fit_transform(source, target, correspondances):
    
    source_correspondances = source[correspondances[:, 0]]
    target_correspondances = target[correspondances[:, 1]]

    centroid_source = np.mean(source_correspondances, axis=0)
    centroid_target = np.mean(target_correspondances, axis=0)

    source_centered = source_correspondances - centroid_source
    target_centered = target_correspondances - centroid_target

    covariance_matrix = source_centered.T @ target_centered
    left_singular, _, right_singular_T = np.linalg.svd(covariance_matrix)
    rotation_matrix = right_singular_T.T @ left_singular.T
    
    if np.linalg.det(rotation_matrix) < 0:
        right_singular_T[-1, :] *= -1
        rotation_matrix = right_singular_T.T @ left_singular.T
    translation = centroid_target -rotation_matrix @ centroid_source

    dimension = rotation_matrix.shape[0]
    iteration_transformation = np.eye(dimension + 1)
    iteration_transformation[:dimension, :dimension] = rotation_matrix
    iteration_transformation[:dimension, dimension] = translation
    
    return iteration_transformation 

    
def transform_points(points, transformation):
    
    ones = np.ones((points.shape[0], 1))
    points_homogeneous = np.column_stack([points, ones])
    
    points_transformed = (transformation @ points_homogeneous.T).T
    
    points_transformed = points_transformed[:, :points.shape[1]]
    
    return points_transformed


def calculate_rmse(distances):

    squared_distances = distances**2
    mse = np.mean(squared_distances)
    rmse = np.sqrt(mse)
    
    return rmse 

def icp(target, source,
        max_correspondance_distance = 1000,
        max_iterations = 4,
        metric_delta_threshold = 1e-20):
    src = source.copy()
    prev_metric = float('inf')
    history = []
    dim = source.shape[1]
    total_transformation = np.eye(dim + 1)

    for i in range(max_iterations):
        # Step 1:
        distances, correspondances = calculate_distances_and_correspondences(
            target, src,
            max_correspondance_distance
            )
        
        # Step 2:
        iteration_transformation = calculate_best_fit_transform(src, target, correspondances)
        
        # Step 3:
        total_transformation = iteration_transformation @ total_transformation
        
        # Step 4:
        src = transform_points(src, iteration_transformation)
        
        # Step 5:
        metric = calculate_rmse(distances)
        
        history.append((metric, total_transformation))
        if abs(prev_metric - metric) < metric_delta_threshold:
            break
        prev_metric = metric
    
    return total_transformation, history