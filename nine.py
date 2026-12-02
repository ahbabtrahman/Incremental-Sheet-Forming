import numpy as np
 
length = 30.0                 
radius = 18.5                
spacing = 0.5                 
z_draw = 0.0                  
z_clearance = 10.0             
 
# Straight line
n_line = int(np.ceil(length / spacing)) + 1
line_x = np.full(n_line, radius)
line_y = np.linspace(-length, 0, n_line)
 
# Circle
n_circle = int(np.ceil(2 * np.pi * radius / spacing)) + 1
a = np.linspace(0, 2 * np.pi, n_circle)
circle_x = radius * np.cos(a)
circle_y = radius * np.sin(a)
 
# Join them 
points = np.column_stack([
    np.concatenate([line_x, circle_x[1:]]),
    np.concatenate([line_y, circle_y[1:]]),
])
 
# Add z
path = np.column_stack([points, np.full(len(points), z_draw)])
start_hover = [points[0, 0], points[0, 1], z_clearance]
end_hover = [points[-1, 0], points[-1, 1], z_clearance]
path = np.vstack([start_hover, path, end_hover])
 
np.savetxt("nine.csv", path, delimiter=",", fmt="%.4f")
print(f"Saved {len(path)} points to nine.csv")