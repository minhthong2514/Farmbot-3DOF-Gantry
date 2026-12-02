import cv2
import numpy as np
import threading
import time
import queue
from yolov5_trt import YoLov5TRT

# Load calibration data
Camera_params = np.load("/home/minhthong/Desktop/code/farmbot/calib-camera/camera_params.npz")
Camera_offsets = np.load("/home/minhthong/Desktop/code/farmbot/calib-camera/camera_offset.npz")
Camera_extrinsic = np.load("/home/minhthong/Desktop/code/farmbot/calib-camera/camera_extrinsic.npz")

# =========================
# Mapping class
# =========================
class Mapping:
    def __init__(self, uart):
        self.uart = uart
        self.camera = None
        self.limit_x_wp, self.limit_y_wp, self.limit_z_wp = np.array([200, 80, 150], dtype=np.int32)
        self.source_pickup_pos = np.array([180, 20], dtype=np.int32)
        self.step_move = 20
        self.dir_move = 1
        self.numbers_of_bag = 0
        self.tissues_per_bag = None
        self.final_positions_lst = []

        # Auto-Z parameters separating seedling pickup vs. bag placement
        self.Z_MAX_LIMIT_MM = 150.0             # Full downward stroke limit
        self.SEEDLING_PICK_OFFSET_MM = 0.0      # Offset from Z_MAX_LIMIT_MM for seedlings near table
        self.BAG_PASS_CLEARANCE_MM = 15.0       # Clearance above bag rim (10-20mm) when traveling with seedling
        self.BAG_PLANT_DEPTH_MM = 20.0          # Depth below bag rim (mm) to insert/plant seedling
        self.BAG_DEFAULT_HEIGHT_MM = 65.0       # Used when the bag height is not measured yet
        self.VIEW_Z_MAX_MM = 20.0               # Max Z (camera lowered) while viewing the bag
        
        # Homography and intrinsic matrix
        self.H_tissue = Camera_params["H_tissue"]
        # self.H_bag = Camera_params["H_bag"]
        # self.H = self.H_bag                                 # Default is Homo of bag
        self.H = self.H_tissue
        self.K = Camera_params["K"]
        self.dist = Camera_params["dist"]

        # Ray-casting extrinsic
        self.R = Camera_extrinsic["R"].astype(np.float64)
        self.t = Camera_extrinsic["t"].astype(np.float64).reshape(3, 1)
        self.C_robot = (-self.R.T @ self.t).ravel()

        # Fixed mechanical offset (camera -> gripper), measured manually
        self.camera_gripper_mm = np.array([16.0, -24.25, 125.0], dtype=np.float32)

        # self.camera_gripper_mm = np.array([11.0, -29.25], dtype=np.float32)
        self.offset_tissue = Camera_offsets["offset_tissue"] * -1.0
        # self.offset_bag = Camera_offsets["offset_bag"] * -1.0
        # self.camera_gripper_mm = self.offset_bag            # Default is offset of bag
        #print(self.offset_bag, self.offset_tissue, self.camera_gripper_mm)
        # Current camera position in base coordinate (updated externally)
        self.base_camera_mm = np.array([0.0, 0.0], dtype=np.float32)

        # Latest detected bag position in camera coordinate
        self.camera_bag_mm = np.array([np.nan, np.nan], dtype=np.float32)

        # Thread lock
        self.lock = threading.Lock()

        # Optical center in pixel
        self.cx = self.K[0, 2]
        self.cy = self.K[1, 2]
        p_center = np.array([self.cx, self.cy, 1.0], dtype=np.float32)

        # Optical center mapped to mm
        P_center_mm = self.H @ p_center
        self.center_mm = P_center_mm[:2] / P_center_mm[2]

        self.BAG_REAL_X_MM = 123.0
        self.BAG_REAL_Y_MM = 86.0

        # Sprout tray plane in the robot frame (Z points down: higher than the table => negative)
        self.TRAY_HEIGHT_ABOVE_TABLE_MM = 0.0
        self.Z_TRAY_MM = -self.TRAY_HEIGHT_ABOVE_TABLE_MM

    def import_camera_to_mapping(self, camera):
        self.camera = camera

    def compute_euclidean_dist(self, pos1, pos2=np.array([0, 0])):
        p1 = np.array(pos1)
        p2 = np.array(pos2)
        return np.sqrt(np.sum((p1 - p2)**2))

    def pixel_to_world(self, u, v):
        # Undistort single point using camera's dist coefficients
        src_pt = np.array([[[u, v]]], dtype=np.float32)
        
        # Access dist directly from the imported camera object
        dst_pt = cv2.undistortPoints(src_pt, self.K, self.camera.dist, P=self.K)
        u_clean = dst_pt[0][0][0]
        v_clean = dst_pt[0][0][1]

        # Convert clean pixel to mm using homography
        p = np.array([u_clean, v_clean, 1.0], dtype=np.float32)
        P_mm = self.H @ p
        P_mm = P_mm[:2] / P_mm[2]

        # Relative to image center
        return P_mm - self.center_mm

    def pixel_to_world_3d(self, u, v, z_estimated_mm):
        pts = np.array([[[u, v]]], dtype=np.float64)
        undistorted_pt = cv2.undistortPoints(pts, self.K, self.dist)
        x_norm = undistorted_pt[0][0][0]
        y_norm = undistorted_pt[0][0][1]

        P_cam = z_estimated_mm * np.array([x_norm, y_norm, 1.0], dtype=np.float64)
        P_world = self.R.T @ P_cam

        return P_world   
    
    def estimate_depth_from_bbox(self, bbox_w_px, bbox_h_px):
        if bbox_w_px <= 0 or bbox_h_px <= 0:
            return abs(float(self.C_robot[2]))
        fx, fy = self.K[0, 0], self.K[1, 1]
        z_from_x = (fx * self.BAG_REAL_X_MM) / float(bbox_w_px)
        z_from_y = (fy * self.BAG_REAL_Y_MM) / float(bbox_h_px)
        return (z_from_x + z_from_y) / 2.0
    
    def estimate_depth_from_plane(self, u, v, z_plane_mm):
        # Depth along the camera ray so that the point lies on the horizontal plane Z = z_plane_mm
        pts = np.array([[[u, v]]], dtype=np.float64)
        undistorted_pt = cv2.undistortPoints(pts, self.K, self.dist)
        ray_cam = np.array([undistorted_pt[0][0][0], undistorted_pt[0][0][1], 1.0], dtype=np.float64)
        v_z = (self.R.T @ ray_cam)[2]
        if abs(v_z) < 1e-9:
            return None   
        
        return (z_plane_mm - self.C_robot[2]) / v_z
        
    def update_object_from_pixel(self, all_object_pixels):
        # Update bag position in camera frame
        temp_list = []

        # Get value of the each position
        for u, v in all_object_pixels:
            mm_offset = self.pixel_to_world(u, v)
            temp_list.append(mm_offset)
            
        with self.lock:
            if temp_list:
                self.camera_bag_mm = np.array(temp_list, dtype=np.float32)
                # print(self.camera_bag_mm)
            else:
                self.camera_bag_mm = None
                
    def update_base_camera_position(self, x_mm, y_mm):
        # Update camera position from motion system
        with self.lock:
            self.base_camera_mm[:] = [x_mm, y_mm]

    def compute_final_base_position(self, custom_objects=None, is_3d=False):
        list_final_positions = []

        with self.lock:
            target_objects = custom_objects if custom_objects is not None else self.camera_bag_mm
            # Check if data is missing or if robot position is invalid
            if (target_objects is None or np.isnan(self.base_camera_mm).any()):
                return None
             
            # Ensure bags is treated as a 2D array (N, 2)
            bags = target_objects
            if bags.ndim == 1:
                bags = [bags]

            for item in bags:
                if np.isnan(item).any():
                    continue

                if is_3d:
                    sign_x = 1.0
                    sign_y = 1.0
                    target_x = self.base_camera_mm[0] + (sign_x * item[0]) - self.camera_gripper_mm[0]
                    target_y = self.base_camera_mm[1] + (sign_y * item[1]) - self.camera_gripper_mm[1]
                    final_position = np.array([target_x, target_y])
                    #print(final_position)
                else:
                    bag_base_mm = self.base_camera_mm + item
                    final_position = bag_base_mm - self.camera_gripper_mm
                    target_x, target_y = final_position[0], final_position[1]

                if 0 <= target_x <= self.limit_x_wp and 0 <= target_y <= self.limit_y_wp:
                    list_final_positions.append(final_position.copy())

        if not list_final_positions:
            return None
        # Returns a list (can be empty, have 1 object, or multiple objects)
        return list_final_positions
    
    def get_camera_bag_mm(self):
        with self.lock:
            return self.camera_bag_mm.copy()     

    def _get_bag_height_from_camera(self):
        if self.camera is None:
            return None
        with self.camera.lock:
            bags_snapshot = list(self.camera.last_detected_bags)
        if not bags_snapshot:
            return None

        best_bag = min(
            bags_snapshot,
            key=lambda b: (b['center'][0] - self.cx) ** 2 + (b['center'][1] - self.cy) ** 2
        )
        h_mm = best_bag.get('height_mm')
        if h_mm is None:
            u_b, v_b = best_bag['center']
            w_px, h_px = best_bag['size_px']
            depth_b = self.estimate_depth_from_bbox(w_px, h_px)
            p_bag_3d = self.pixel_to_world_3d(u_b, v_b, depth_b)
            h_mm = -(float(self.C_robot[2]) + float(p_bag_3d[2]))

        if h_mm is None or np.isnan(h_mm) or np.isinf(h_mm) or h_mm < 0:
            return None
        return float(h_mm)

    def _compute_z_pass_above_bag(self, bag_height_mm):
        # Z smaller = higher up; if bag height is unknown, return 0 for safety
        if bag_height_mm is None:
            return 0
        z_pass = (
            self.Z_MAX_LIMIT_MM
            - float(bag_height_mm)
            # - float(self.camera_gripper_mm[2])
            - self.BAG_PASS_CLEARANCE_MM
        )
        return int(np.clip(round(z_pass), 0, self.Z_MAX_LIMIT_MM))

    def _compute_z_plant_into_bag(self, bag_height_mm):
        # Z larger = lower down (below bag rim); if bag height is unknown, return 0 for safety
        if bag_height_mm is None:
            return 0
        z_rim = (
            self.Z_MAX_LIMIT_MM
            - float(bag_height_mm)
            # - float(self.camera_gripper_mm[2])
        )
        z_plant = z_rim + self.BAG_PLANT_DEPTH_MM
        return int(np.clip(round(z_plant), 0, self.Z_MAX_LIMIT_MM))

    def _compute_view_xy(self, bag_final_xy, bag_height_mm=None, z_now=0.0):
        # Carriage XY that puts the bag centre exactly on the optical centre (cx, cy), compensating the camera tilt
        h = self.BAG_DEFAULT_HEIGHT_MM if bag_height_mm is None else float(bag_height_mm)
        # Camera-to-bag-top distance along the optical axis (camera is lowered by z_now)
        depth_c = (-h - (float(self.C_robot[2]) + float(z_now))) / float(self.R[2, 2])
        # Horizontal offset (x, y) of the point seen at (cx, cy)
        off_c = depth_c * self.R[2, :2]
        view_x = bag_final_xy[0] + self.camera_gripper_mm[0] - off_c[0]
        view_y = bag_final_xy[1] + self.camera_gripper_mm[1] - off_c[1]
        return view_x, view_y
    
    def _align_optical_center_to_bag(self, request=2, max_iters=2, tol_mm=2.0, max_step_mm=25.0):
        if self.camera is None:
            return

        fx, fy = float(self.K[0, 0]), float(self.K[1, 1])

        for _ in range(max_iters):
            with self.camera.lock:
                bags_snapshot = list(self.camera.last_detected_bags)
            if not bags_snapshot:
                break

            best_bag = min(
                bags_snapshot,
                key=lambda b: (b['center'][0] - self.cx) ** 2 + (b['center'][1] - self.cy) ** 2
            )
            u_b, v_b = best_bag['center']
            w_px, h_px = best_bag['size_px']
            depth_b = self.estimate_depth_from_bbox(w_px, h_px)

            pts = np.array([[[u_b, v_b]], [[self.cx, self.cy]]], dtype=np.float64)
            undist = cv2.undistortPoints(pts, self.K, self.dist, P=self.K)
            du_px = float(undist[0, 0, 0] - undist[1, 0, 0])
            dv_px = float(undist[0, 0, 1] - undist[1, 0, 1])

            # Offset from optical center to bag center along camera optical axes
            cam_dx = (du_px * depth_b) / fx
            cam_dy = (dv_px * depth_b) / fy

            step_x = float(np.clip(cam_dx, -max_step_mm, max_step_mm))
            step_y = float(np.clip(cam_dy, -max_step_mm, max_step_mm))
            if np.hypot(step_x, step_y) <= tol_mm:
                break

            next_x = int(np.clip(round(self.uart.axes["X"] + step_x), 0, self.limit_x_wp))
            next_y = int(np.clip(round(self.uart.axes["Y"] + step_y), 0, self.limit_y_wp))
            if next_x == self.uart.axes["X"] and next_y == self.uart.axes["Y"]:
                break

            self.uart.axes["X"], self.uart.axes["Y"] = next_x, next_y
            self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
            self.wait_for_arrival(request)
            time.sleep(0.8)
            
    def get_final_position(self, result, object_label=None):
        # Wait 1 second for the robot to stabilize
        time.sleep(1)

        # Update motor axes from the current robot result
        self.uart.axes["X"] = result["Current_X"]
        self.uart.axes["Y"] = result["Current_Y"]

        # Update current position for calculating
        self.update_base_camera_position(self.uart.axes["X"], self.uart.axes["Y"])   
        
        # object_label = self.camera.get_current_detected_label()
        # Only auto-detect when the caller did not pass a usable label
        if object_label not in ("bag", "banana", "strawberry", "sweet potato"):
            object_label = self.camera.get_current_detected_label()

        # Select Homography matrix and camera-gripper offset based on object type
        if object_label == "bag":
            if self.camera is None:
                return None
            with self.camera.lock:
                bags_data = list(self.camera.last_detected_bags) 

            if not bags_data:
                with self.lock:
                    self.camera_bag_mm = None
                return self.compute_final_base_position()

            results_xyh = []
            for item in bags_data:
              u, v = item['center']
              w_px, h_px = item['size_px']
              depth = self.estimate_depth_from_bbox(w_px, h_px)
              p_world = self.pixel_to_world_3d(u, v, depth)

              target_x = self.base_camera_mm[0] + float(p_world[0]) - self.camera_gripper_mm[0]
              target_y = self.base_camera_mm[1] + float(p_world[1]) - self.camera_gripper_mm[1]
              if 0 <= target_x <= self.limit_x_wp and 0 <= target_y <= self.limit_y_wp:
                  bag_h = item.get("height_mm")
                  h_val = np.nan if (bag_h is None or np.isnan(bag_h)) else float(bag_h)
                  results_xyh.append([target_x, target_y, h_val])

            with self.lock:
                self.camera_bag_mm = np.array([r[:2] for r in results_xyh], dtype=np.float64) if results_xyh else None

            return results_xyh if results_xyh else None

        elif object_label in ("banana", "strawberry", "sweet potato"):
            with self.camera.lock:
                if object_label == "banana":
                    items = list(self.camera.last_detected_banana)
                elif object_label == "strawberry":
                    items = list(self.camera.last_detected_strawberry)
                else:
                    items = list(self.camera.last_detected_sweet_potato)
            
            world_points = []
            for item in items:
                u, v = item['center']
                depth = self.estimate_depth_from_plane(u, v, self.Z_TRAY_MM)
                if depth is None:
                    continue
                world_points.append(self.pixel_to_world_3d(u, v, depth))

            with self.lock:
                self.camera_bag_mm = np.array(world_points, dtype=np.float64) if world_points else None

            return self.compute_final_base_position(is_3d=True)
        else:
            #print("[ERROR] object_label is missing/unknown in get_final_position!")
            return None
        
    def wait_for_arrival(self, request):
        arrival_flag = False
        while not arrival_flag:
            try:
                result = self.uart.incoming_mailbox.get(timeout=2.0)
                if result["type"] == 6:
                    dist_x = abs(result["Current_X"] - self.uart.axes["X"])
                    dist_y = abs(result["Current_Y"] - self.uart.axes["Y"])
                    dist_z = abs(result["Current_Z"] - self.uart.axes["Z"])
                    if dist_x < 1.0 and dist_y < 1.0 and dist_z < 1.0:
                        arrival_flag = True
            except queue.Empty:
                frame = [request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper]
                self.uart.send_data(frame)
                
    def moveZ_Up_Down(self, request=2, safe_z_up=0):
        z_pick = self.Z_MAX_LIMIT_MM - self.TRAY_HEIGHT_ABOVE_TABLE_MM - self.SEEDLING_PICK_OFFSET_MM
        z_pick = int(np.clip(round(z_pick), 0, self.Z_MAX_LIMIT_MM))
        z_up = int(np.clip(round(safe_z_up), 0, z_pick))

        # --- PHASE 1: MOVE GRIPPER DOWN ---
        # Open gripper firstly
        self.uart.gripper = 90
        self.uart.send_data([3, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
        time.sleep(0.5)

        # Move Z after
        self.uart.axes["Z"] = z_pick  
        frame_down = [request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper]
        self.uart.send_data(frame_down)
        print(f"\nMoving Z DOWN to: [{self.uart.axes['X'], self.uart.axes['Y'], self.uart.axes['Z']}]")
        
        # Wait for Z to reach the DOWN position
        arrival_z_down = False
        
        while not arrival_z_down:
            try:
                result = self.uart.incoming_mailbox.get(timeout=2)
                if result["type"] == 6:
                    # Verify if current Z is within 1.0mm of target
                    if abs(result["Current_Z"] - self.uart.axes["Z"]) < 1.0:
                        # print("Z reached target: DOWN")
                        arrival_z_down = True
                        time.sleep(0.5)             # Stop in 0.5s
            except queue.Empty:
                self.uart.send_data(frame_down)

        # Close gripper in 0.5s
        self.uart.gripper = 20
        self.uart.send_data([3, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
        time.sleep(0.5)

        # --- PHASE 2: MOVE GRIPPER UP ---
        self.uart.axes["Z"] = z_up  # Set target to home position
        frame_up = [request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper]
        
        print(f"Moving Z UP to: [{self.uart.axes['X'], self.uart.axes['Y'], self.uart.axes['Z']}]")
        self.uart.send_data(frame_up)

        # Wait for Z to reach the UP position
        arrival_z_up = False    
        while not arrival_z_up:
            try:
                result = self.uart.incoming_mailbox.get(timeout=2)
                if result["type"] == 6:
                    # Verify if current Z returned to 0
                    if abs(result["Current_Z"] - self.uart.axes["Z"]) < 1.0:
                        # print("Z reached target: UP")
                        arrival_z_up = True
            except queue.Empty:
                self.uart.send_data(frame_up)
        
    def moving(self, request=2):
        list_raw_final_position = []
        print("\n[MAPPING] Starting scanning process...")

        while True:
            # Init target coordinate frame
            frame = [request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper]

            # CLEAR MAILBOX
            while not self.uart.incoming_mailbox.empty():
                try: self.uart.incoming_mailbox.get_nowait()
                except: break

            # SEND MOVE COMMAND
            self.uart.send_data(frame)

            # Init flag and counting
            arrival_flag = False            
            start_time = time.time()

            while not arrival_flag:
                try:
                    # Wait for Motion Complete (Type 6) from Move Command
                    result = self.uart.incoming_mailbox.get(timeout=2.0)
                    
                    if result["type"] == 6:
                        # time.sleep(1)           # Sleep for waiting camera
                        # NOW ASK FOR ACTUAL POSITION
                        # self.uart.request_ask_current_position(request=0)
                        # result = self.uart.incoming_mailbox.get(timeout=1.0)
                        print("\n--- RESPONSE FROM MCU ---")
                        print(f"Type : {result['type']}")
                        print(f"X    : {result['Current_X']} mm")
                        print(f"Y    : {result['Current_Y']} mm")
                        print(f"Z    : {result['Current_Z']} mm")
                        print(f"Grip : {result['gripper']} deg")

                        # Update axes with current position from ASK command
                        # self.uart.axes["X"] = result["Current_X"]
                        # self.uart.axes["Y"] = result["Current_Y"]
                        
                        # self.update_base_camera_position(self.uart.axes["X"], self.uart.axes["Y"])

                        # Computing final position now
                        # raw_final_position = self.compute_final_base_position()
                        # label = self.camera.get_current_detected_label()
                        raw_final_position = self.get_final_position(result, object_label="bag")            # Mapping must detect only bag, no need to detect other labels
                        print(f"Raw final position [x, y, h]: {raw_final_position}")
                        if raw_final_position is not None:
                            list_raw_final_position.extend(raw_final_position)
                                
                        arrival_flag = True 
                    
                except queue.Empty:
                    print(f"[!] Timeout waiting for Type 6 at ({self.uart.axes['X']})...")
                    self.uart.request_ask_current_position(request=0)
                    if time.time() - start_time > 15.0: 
                        return list_raw_final_position

            # CHECK FINISH CONDITION
            if self.uart.axes["Y"] >= self.limit_y_wp:
                if (self.dir_move == 1 and self.uart.axes["X"] >= self.limit_x_wp) or \
                   (self.dir_move == -1 and self.uart.axes["X"] <= 0):
                    return list_raw_final_position

            # CALCULATE NEXT STEP TO MOVE
            self.uart.axes["X"] += self.dir_move * self.step_move
            
            # Row switching logic
            if self.uart.axes["X"] > self.limit_x_wp:
                self.uart.axes["X"] = self.limit_x_wp
                self.uart.axes["Y"] += self.step_move
                self.dir_move = -1
            elif self.uart.axes["X"] < 0:
                self.uart.axes["X"] = 0
                self.uart.axes["Y"] += self.step_move
                self.dir_move = 1
            
            time.sleep(0.05)

    def filtering_positions_lst(self, raw_list):
        # Convert the Python List to a Numpy Array before processing
        if not raw_list:
            print("Error: No positions were collected!")
            return []
        
        normalized = []
        for entry in raw_list:
            arr = np.asarray(entry, dtype=np.float64).ravel()
            if arr.size >= 3:
                normalized.append([arr[0], arr[1], arr[2]])
            elif arr.size == 2:
                normalized.append([arr[0], arr[1], np.nan])

        if not normalized:
            print("Error: No valid positions were collected!")
            return []
        
        position_lst = np.array(normalized, dtype=np.float64)
        position_lst_sorted = position_lst[position_lst[:, 0].argsort()]

        # --- STEP 1: Preliminary Clustering (Absolute threshold for X and Y) ---
        pre_clusters = []
        threshold_val = 2.0  # 2mm Threshold
        
        curr_group = [position_lst_sorted[0]]
        for i in range(1, len(position_lst_sorted)):
            prev_point = curr_group[-1]
            curr_point = position_lst_sorted[i]

            if abs(curr_point[0] - prev_point[0]) <= threshold_val and \
               abs(curr_point[1] - prev_point[1]) <= threshold_val:
                curr_group.append(curr_point)
            else:
                pre_clusters.append(np.array(curr_group))
                curr_group = [curr_point]
        pre_clusters.append(np.array(curr_group))

        # --- STEP 2: Fine Filtering around Centroid ---
        final_clusters = []
        for cluster in pre_clusters:
            center_xy = np.mean(cluster[:, :2], axis=0)
            refined_group = cluster[
                (np.abs(cluster[:, 0] - center_xy[0]) <= threshold_val) &
                (np.abs(cluster[:, 1] - center_xy[1]) <= threshold_val)
            ]
            if len(refined_group) > 0:
                final_clusters.append(refined_group)

        # --- STEP 3: Sort clusters by size (Descending: Highest point count first) ---
        sorted_clusters = sorted(final_clusters, key=len, reverse=True)

        # --- STEP 4: Select n + 1 groups for analysis ---
        num_to_keep = self.numbers_of_bag + 1
        final_selection = sorted_clusters[:num_to_keep]

        # --- STEP 5: Delta Logic and Coordinate Extraction ---
        should_remap = False
        final_positions = []
        warning_msg = ""

        if len(sorted_clusters) >= self.numbers_of_bag:
            if len(sorted_clusters) > self.numbers_of_bag:
                count_n = len(sorted_clusters[self.numbers_of_bag - 1])      # Last valid object count
                count_n_plus_1 = len(sorted_clusters[self.numbers_of_bag]) # First noise/suspected count
                delta = count_n - count_n_plus_1
            
                if delta < 1:
                    should_remap = True
                    warning_msg = f"WARNING: Low Delta ({delta}). Group {self.numbers_of_bag+1} is too similar to actual objects!"
                else:
                    warning_msg = f"SAFE: Valid Delta ({delta})."
            else:
                warning_msg = "SAFE: No significant noise detected."

            if not should_remap:
                valid_clusters = sorted_clusters[:self.numbers_of_bag]
                valid_clusters.sort(key=lambda c: self.compute_euclidean_dist(np.mean(c[:, :2], axis=0)))
                
                #Extract final coordinates in the new optimized order
                for cluster in valid_clusters:
                    avg_xy = np.mean(cluster[:, :2], axis=0)
                    valid_h = cluster[:, 2][~np.isnan(cluster[:, 2])]
                    avg_h = float(np.median(valid_h)) if len(valid_h) > 0 else float(self.BAG_DEFAULT_HEIGHT_MM)

                    x_int = int(np.floor(avg_xy[0] + 0.5))
                    y_int = int(np.floor(avg_xy[1] + 0.5))
                    h_val = round(avg_h, 2)
                    final_positions.append([x_int, y_int, h_val])
        else:
            warning_msg = "ERROR: Failed to find the required number of clusters."

        # --- DEBUG & RESULTS ---
        print(f"\n--- 3D SYSTEM ANALYSIS (n={self.numbers_of_bag}) ---")
        # Logic display adjusted to show actual pick order if not re-mapping
        display_list = valid_clusters if (not should_remap and len(final_positions) > 0) else final_selection
        
        for i, g in enumerate(display_list):
            label = "[VALID OBJECT]" if i < self.numbers_of_bag else "[SUSPECTED NOISE]"
            centroid_xy = np.mean(g[:, :2], axis=0)
            dist = np.sqrt(centroid_xy[0]**2 + centroid_xy[1]**2)
            h_info = f" | H: {final_positions[i][2]}mm" if (not should_remap and i < len(final_positions)) else ""
            print(f"Rank {i+1} {label}: {len(g)} points | Dist: {dist:.1f}mm | Centroid: {np.round(centroid_xy, 1)}{h_info}")

        print("-" * 50)
        if should_remap:
            print(f"CONCLUSION: {warning_msg} -> RE-MAPPING REQUIRED!")
            return []
        print(f"CONCLUSION: {warning_msg} -> Ready.")
            
        return final_positions
        
    def mapping(self, request=2):
        # Reset final positions list for mapping
        self.final_positions_lst = []

        # Reset coordinate to NaN before starting a new scan
        with self.lock:
            self.camera_bag_mm = np.array([np.nan, np.nan], dtype=np.float32)

        try:
            self.numbers_of_bag = int(input("Enter the actual number of bags (n): "))
        except ValueError:
            print("Invalid input! Please enter an integer.")
            self.numbers_of_bag = 0
        
        # Request homing before mapping
        self.uart.request_homing(request=5)
        homing_flag = False
        print("\n[HOMING] Robot is homing...")

        # Start homing
        while not homing_flag:
            try:
                result = self.uart.incoming_mailbox.get()
                # print(result)
                if result["type"] == 6:
                    print("\n[HOMING] Homing is done!")
                    homing_flag = True

            except queue.Empty:
                print("[HOMING] Error!")
                return []
        
        time.sleep(2)

        if self.numbers_of_bag != 0:
            # Step 1: Execute the movement and collect raw points
            raw_list = self.moving()
            if not raw_list:
                print("[MAPPING] Error: No data collected during scan.")
                return []

            print("[MAPPING] Scanning finished. Analyzing data...")
            self.final_positions_lst = self.filtering_positions_lst(raw_list)
            print(f"Final positions are: {self.final_positions_lst}")
            time.sleep(2)
            # Go to base
            self.uart.axes = {"X": 0, "Y": 0, "Z": 0}
            frame = [request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper]
            self.uart.send_data(frame)
    
    def calculate_tissues_drop_pos(self, bag_base_pos, dropped_count=0, margin=5, gap_dist=10, object_label=None):
        # Default drop position is the center of the bag
        final_x = bag_base_pos[0]
        final_y = bag_base_pos[1]

        if object_label is None:
            print("[ERROR] object_label is missing in calculate_tissues_drop_pos!")
            return int(final_x), int(final_y)
        
        with self.camera.lock:
            if object_label == "banana":
                detected_at_bag = list(self.camera.last_detected_banana)
            elif object_label == "strawberry":
                detected_at_bag = list(self.camera.last_detected_strawberry)
            elif object_label == "sweet potato":
                detected_at_bag = list(self.camera.last_detected_sweet_potato)
            else:
                detected_at_bag = []
                
            detected_bags = list(self.camera.last_detected_bags)

        if not detected_bags: 
            return int(final_x), int(final_y)

        bag_w, bag_h = self.BAG_REAL_X_MM, self.BAG_REAL_Y_MM
        w2, h2 = self.current_tissue_size 

        # Define priority patterns based on margin
        r_x, r_y = (bag_w / 2 - margin), (bag_h / 2 - margin)
        
        if self.tissues_per_bag == 1:
            priority_points = [(0, 0)]
            
        elif self.tissues_per_bag == 2:
            # For 2 tissues: Always use Diagonal corners first to avoid center
            priority_points = [(-r_x, -r_y), (r_x, r_y), (0, 0)]
        else:
            # For 3+ tissues: 4 corners (Skip center to keep space open)
            priority_points = [
                (-r_x, -r_y), # Corner 1 (Top-Left)
                (r_x, r_y),   # Corner 2 (Bottom-Right)
                (r_x, -r_y),  # Corner 3 (Top-Right)
                (-r_x, r_y)   # Corner 4 (Bottom-Left)
            ]

        # Use dropped_count to determine the starting priority point
        # This ensures we don't pick the same corner twice even if AI misses previous tissues
        start_idx = dropped_count % len(priority_points)
        
        # Create a search list starting from the intended priority index
        search_points = priority_points[start_idx:] + priority_points[:start_idx]

        chosen_offset = None
        cam_x, cam_y = self.uart.axes["X"], self.uart.axes["Y"]   # camera position while scanning the bag

        for target_x, target_y in search_points:
            is_valid = True
            for tissue in detected_at_bag:
                w1, h1 = tissue['size']
                u, v = tissue['center']
                depth = self.estimate_depth_from_plane(u, v, self.Z_TRAY_MM)
                if depth is None:
                    continue
                off = self.pixel_to_world_3d(u, v, depth)
                # Tissue position in the same "final position" frame as bag_base_pos
                x1 = cam_x + off[0] - self.camera_gripper_mm[0]
                y1 = cam_y + off[1] - self.camera_gripper_mm[1]

                req_dist_x = (w1 / 2) + (w2 / 2) + gap_dist
                req_dist_y = (h1 / 2) + (h2 / 2) + gap_dist

                if abs(bag_base_pos[0] + target_x - x1) < req_dist_x and abs(bag_base_pos[1] + target_y - y1) < req_dist_y:
                    is_valid = False
                    break
            
            if is_valid:
                chosen_offset = (target_x, target_y)
                break
        
        # Final position assignment and logging
        if chosen_offset is not None:
            final_x += chosen_offset[0]
            final_y += chosen_offset[1]
            
            # Specific log for the first tissue placement
            if dropped_count == 0:
                print(f"[LOGIC] First Tissue: Placed at {chosen_offset}")
            else:
                print(f"[LOGIC] Tissue {dropped_count + 1}/{self.tissues_per_bag}: Found spot at {chosen_offset}")
        else:
            print(f"[LOGIC] Warning: All priority spots blocked for Tissue {dropped_count + 1}")

        return int(final_x), int(final_y)
    
    # def calculate_tissues_drop_pos(self, bag_base_pos):
    #     # Default drop position is the center of the bag
    #     final_x = bag_base_pos[0]
    #     final_y = bag_base_pos[1]

    #     with self.camera.lock:
    #         detected_at_bag = list(self.camera.last_detected_tissues)
    #         detected_bags = list(self.camera.last_detected_bags)

    #     # Return to center if no bag is detected
    #     if not detected_bags: 
    #         return int(final_x), int(final_y)

    #     # Get the real-world dimensions of the bag
    #     bag_w, bag_h = detected_bags[0]['size']

    #     # Start at the first bag 
    #     if len(detected_at_bag) == 0:
    #         # Position seed at Top-Left corner with 5mm margin from edges
    #         edge_offset_x = -(bag_w / 2 - 5)
    #         edge_offset_y = -(bag_h / 2 - 5)
    #         final_x += edge_offset_x
    #         final_y += edge_offset_y
    #         print(f"[LOGIC] First Seed: Placed at top-left corner")

    #     # Start at the second bag
    #     else:
    #         # Get size of current bag
    #         w1, h1 = detected_at_bag[0]['size']
    #         # Convert pixel of current bag to mm
    #         x1, y1 = self.pixel_to_world(detected_at_bag[0]['center'][0], 
    #                                     detected_at_bag[0]['center'][1])
    #         # Get data of tissue is detected from thread process camera
    #         w2, h2 = self.current_tissue_size 

    #         # Calculate required center-to-center distance for a 10mm gap between BBox edges
    #         # Formula: (Width1/2) + (Width2/2) + 10mm
    #         req_dist_x = (w1 / 2) + (w2 / 2) + 10
    #         req_dist_y = (h1 / 2) + (h2 / 2) + 10

    #         # Check if placing Seed 2 at (0,0) center violates the 10mm gap
    #         if abs(x1) < req_dist_x and abs(y1) < req_dist_y:
    #             # Calculate necessary shift to reach the 10mm safety threshold
    #             shift_x = req_dist_x - abs(x1)
    #             # Shift in the opposite direction of Seed 1
    #             avoid_x = shift_x if x1 < 0 else -shift_x
                
    #             # Boundary check: Ensure Seed 2 center stays within bag limits (5mm from edge)
    #             limit_x = bag_w / 2 - 5
    #             if abs(final_x + avoid_x - bag_base_pos[0]) > limit_x:
    #                 # If X-axis shift exceeds bag boundary, try Y-axis shift instead
    #                 shift_y = req_dist_y - abs(y1)
    #                 avoid_y = shift_y if y1 < 0 else -shift_y
    #                 final_y += avoid_y
    #                 print(f"[LOGIC] Avoidance: Shifted along Y-axis")
    #             else:
    #                 final_x += avoid_x
    #                 print(f"[LOGIC] Avoidance: Shifted along X-axis")
    #         else:
    #             print("[LOGIC] Center is safe: Placing at bag center")
            
    #     return int(final_x), int(final_y)
    
    def run(self, request=2):
        if len(self.final_positions_lst) == 0:
            print("[RUN] No bags mapped. Please run mapping first!")
            return

        try:
            self.tissues_per_bag = int(input("Enter number of tissues per bag: "))
        except ValueError:
            print("[RUN] Input must be an integer!")
            return
        
        if self.tissues_per_bag >= 0:
            # Initialize task management: [ [x, y], number of tissues ]
            current_tasks = [[list(pos[:2]), self.tissues_per_bag, float(pos[2]) if len(pos) >= 3 else float(self.BAG_DEFAULT_HEIGHT_MM)] for pos in self.final_positions_lst]

            while current_tasks:
                # --- STEP 1: MOVE TO FIXED SOURCE STATION ---
                self.camera.clear_tissue_detections()

                self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"] = (
                    int(self.source_pickup_pos[0]),
                    int(self.source_pickup_pos[1]),
                    0,
                )
                frame_source = [request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper]
                self.uart.send_data(frame_source)

                arrival_source = None
                list_tissues = None
                target_label = None

                while arrival_source is None:
                    try:
                        result = self.uart.incoming_mailbox.get(timeout=2.0)
                        if result["type"] == 6:
                            lbl, tissue_size = self.camera.get_tissue_target()
                            if lbl is not None:
                                self.current_tissue_size = tissue_size
                                detected_positions = self.get_final_position(result, object_label=lbl)
                                if detected_positions and len(detected_positions) > 0:
                                    target_label = lbl
                                    list_tissues = detected_positions
                                    arrival_source = result
                                else:
                                    self.uart.send_data(frame_source)
                            else:
                                self.uart.send_data(frame_source)
                    except queue.Empty:
                        self.uart.send_data(frame_source)

                # --- STEP 2: PICK SEEDLING & LIFT TO SAFE HEIGHT ---
                if not (list_tissues and len(list_tissues) > 0):
                    print("[!] No tissue detected. Retrying source cycle...")
                    continue

                seed_pos = list_tissues[0]
                self.uart.axes["X"], self.uart.axes["Y"] = int(seed_pos[0]), int(seed_pos[1])
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], 0, self.uart.gripper])
                self.wait_for_arrival(request)

                # Default to Z=0 if bag height is not known yet
                bag_h_before_pick = self._get_bag_height_from_camera()
                z_pass_before_pick = self._compute_z_pass_above_bag(bag_h_before_pick)

                self.moveZ_Up_Down(request=request, safe_z_up=z_pass_before_pick)
                self.camera.clear_tissue_detections()

                # --- STEP 3: SELECT NEAREST BAG (PREFER VISIBLE BAGS) ---
                current_robot_pos = [self.uart.axes["X"], self.uart.axes["Y"]]
                with self.camera.lock:
                    visible_bags = list(self.camera.last_detected_bags)

                visible_task_indices = []
                for idx, task in enumerate(current_tasks):
                    tx, ty = task[0][0], task[0][1]
                    for b in visible_bags:
                        w_px, h_px = b['size_px']
                        depth_b = self.estimate_depth_from_bbox(w_px, h_px)
                        p_b = self.pixel_to_world_3d(b['center'][0], b['center'][1], depth_b)
                        bx = self.uart.axes["X"] + p_b[0] - self.camera_gripper_mm[0]
                        by = self.uart.axes["Y"] + p_b[1] - self.camera_gripper_mm[1]
                        if self.compute_euclidean_dist([tx, ty], [bx, by]) < 15.0:
                            visible_task_indices.append(idx)
                            break

                candidate_indices = visible_task_indices if visible_task_indices else range(len(current_tasks))
                nearest_idx = min(
                    candidate_indices,
                    key=lambda i: self.compute_euclidean_dist(current_tasks[i][0], current_robot_pos)
                )
                target_bag_pos = current_tasks[nearest_idx][0]

                # --- STEP 4: MOVE CAMERA TO BAG CENTER & ALIGN (cx, cy) ---
                travel_z = self.uart.axes["Z"]
                view_z = min(travel_z, self.VIEW_Z_MAX_MM)   # keep the camera high enough to see the whole bag
                vx, vy = self._compute_view_xy(target_bag_pos, None, view_z)
                view_x = int(np.clip(round(vx), 0, self.limit_x_wp))
                view_y = int(np.clip(round(vy), 0, self.limit_y_wp))

                self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"] = view_x, view_y, view_z
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                self.wait_for_arrival(request)

                time.sleep(1.5) 
                self._align_optical_center_to_bag(request=request)
                
                # --- STEP 5: COMPUTE PLANT SPOT & LOWER Z BELOW BAG RIM ---
                target_bag_height = self._get_bag_height_from_camera()
                z_pass = self._compute_z_pass_above_bag(target_bag_height)
                z_plant = self._compute_z_plant_into_bag(target_bag_height)

                if target_bag_height is None:
                    print("[AUTO-Z] Bag height unavailable -> Z=0 for safety")
                else:
                    print(f"[AUTO-Z] Bag H={target_bag_height:.1f}mm | z_pass={z_pass}mm | z_plant={z_plant}mm")

                dropped_in_bag = self.tissues_per_bag - current_tasks[nearest_idx][1]
                drop_x, drop_y = self.calculate_tissues_drop_pos(
                    target_bag_pos,
                    dropped_count=dropped_in_bag,
                    object_label=target_label,
                )

                # Move horizontally above bag rim first
                self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"] = drop_x, drop_y, z_pass
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                self.wait_for_arrival(request)

                # Lower Z into bag to plant seedling
                self.uart.axes["Z"] = z_plant
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                self.wait_for_arrival(request)

                # Release gripper
                self.uart.gripper = 90
                self.uart.send_data([3, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                time.sleep(0.5)

                # Lift Z back to safe height above bag rim
                self.uart.axes["Z"] = z_pass
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                self.wait_for_arrival(request)

                self.camera.clear_tissue_detections()

                # --- STEP 6: UPDATE TASK STATUS ---
                current_tasks[nearest_idx][1] -= 1
                if current_tasks[nearest_idx][1] <= 0:
                    print(f"[INFO] Bag at {target_bag_pos} is complete.")
                    current_tasks.pop(nearest_idx)

            print("\n[RUN] All bags filled. Returning home...")
            self.uart.axes = {"X": 0, "Y": 0, "Z": 0}
            self.uart.send_data([request, 0, 0, 0, 90])

    def run_demo(self, request=2):
        print("\n=== [DEMO MODE] STARTING SIMPLIFIED CYCLE ===")
        
        # Fixed bag position for demo (X=100mm, Y=40mm)
        # fixed_bag_pos = [[150.0, 30.0], [180.0, 60.0], [100.0, 100.0]]
        fixed_bag_pos = [[150.0, 30.0, 65.0], [100.0, 100.0, 65.0]]

        print(f"[DEMO] Total simulated bags configured: {len(fixed_bag_pos)}")
        for idx, pos in enumerate(fixed_bag_pos):
            print(f"  -> Bag {idx + 1}: X={pos[0]}, Y={pos[1]}, H={pos[2]}mm")
        # Bypass mapping by hardcoding the simulated bag position
        self.final_positions_lst = fixed_bag_pos

        try:
            self.tissues_per_bag = int(input("Enter number of tissues per bag: "))
        except ValueError:
            print("[DEMO] Input must be an integer!")
            return
        
        if self.tissues_per_bag >= 0:
            # Initialize task queue with the fixed bag position
            current_tasks = [[list(pos[:2]), self.tissues_per_bag, float(pos[2]) if len(pos) >= 3 else float(self.BAG_DEFAULT_HEIGHT_MM)] for pos in self.final_positions_lst]

            while current_tasks:
                # --- STEP 1: MOVE TO FIXED PICKUP STATION (30, 50) ---
                with self.camera.lock:
                    self.camera.last_detected_banana = []
                    self.camera.last_detected_strawberry = []
                    self.camera.last_detected_sweet_potato = []

                self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"] = self.source_pickup_pos[0], self.source_pickup_pos[1], 0
                frame_source = [request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper]
                self.uart.send_data(frame_source)
                
                arrival_source = None
                list_tissues = None
                target_label = None

                while arrival_source is None:
                    try:
                        result = self.uart.incoming_mailbox.get(timeout=2.0)
                        if result["type"] == 6:
                            # Read camera memory to check what model currently detects
                            with self.camera.lock:
                                if len(self.camera.last_detected_banana) > 0:
                                    target_label = "banana"
                                    self.current_tissue_size = self.camera.last_detected_banana[0]['size']
                                elif len(self.camera.last_detected_strawberry) > 0:
                                    target_label = "strawberry"
                                    self.current_tissue_size = self.camera.last_detected_strawberry[0]['size']
                                elif len(self.camera.last_detected_sweet_potato) > 0:
                                    target_label = "sweet potato"
                                    self.current_tissue_size = self.camera.last_detected_sweet_potato[0]['size']

                            # If a valid seedling is detected, fetch its coordinates
                            if target_label is not None:
                                detected_positions = self.get_final_position(result, object_label=target_label)
                                # Validate that we actually locked at least one physical coordinate
                                if detected_positions and len(detected_positions) > 0:
                                    print(f"[DEMO] Locked target: {target_label}. Total items found: {len(detected_positions)}")
                                    list_tissues = detected_positions
                                    arrival_source = result
                                else:
                                    # Frame dropped during calculation, reset target and retry
                                    target_label = None
                                    self.uart.send_data(frame_source)
                            else:
                                # If camera sees nothing, force resent frame to keep thread spinning
                                self.uart.send_data(frame_source)
                    except queue.Empty:
                        self.uart.send_data(frame_source)

                # --- STEP 2: EXECUTE GRIPPER PICK CYCLES ---
                if list_tissues and len(list_tissues) > 0:
                    seed_pos = list_tissues[0]
                    self.uart.axes["X"], self.uart.axes["Y"] = int(seed_pos[0]), int(seed_pos[1])
                    self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], 0, self.uart.gripper])
                    self.wait_for_arrival(request) 
                    
                    # Grip object and return Z axis to home (0)
                    self.moveZ_Up_Down() 

                    with self.camera.lock:
                        if target_label == "banana":
                            self.camera.last_detected_banana = []
                        elif target_label == "strawberry":
                            self.camera.last_detected_strawberry = []
                        elif target_label == "sweet potato":
                            self.camera.last_detected_sweet_potato = []
                else:
                    print("[DEMO] No tissue detected. Scanning source again...")
                    continue

                # --- STEP 3: MOVE TO FIXED BAG AND PLUG ANTI-COLLISION LOGIC ---
                target_bag_pos = current_tasks[0][0]

                # Move camera to fixed bag center with mechanical offsets
                view_x, view_y = self._compute_view_xy(target_bag_pos)
                print(f"view_x: {view_x}")
                print(f"view_y: {view_y}")
                self.uart.axes["X"], self.uart.axes["Y"] = int(view_x), int(view_y)
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], 0, self.uart.gripper])
                self.wait_for_arrival(request)

                # Wait for model to scan current bag surface content
                time.sleep(1.5) 

                # Calculate dropped count to select optimal slot layout
                dropped_in_bag = self.tissues_per_bag - current_tasks[0][1]
                
                # Original slot calculation logic remains untouched
                drop_x, drop_y = self.calculate_tissues_drop_pos(target_bag_pos, dropped_count=dropped_in_bag, object_label=target_label)

                # Move gripper to assigned anti-collision spot
                self.uart.axes["X"], self.uart.axes["Y"] = drop_x, drop_y
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], 0, self.uart.gripper])
                self.wait_for_arrival(request)

                # Lower Z axis into the demo target container
                self.uart.axes["Z"] = 40
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                self.wait_for_arrival(request)

                # Release gripper (Open to 90 degrees)
                self.uart.gripper = 90 
                self.uart.send_data([3, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                time.sleep(0.5) 

                # Return Z axis back to safety height
                self.uart.axes["Z"] = 0
                self.uart.send_data([request, self.uart.axes["X"], self.uart.axes["Y"], self.uart.axes["Z"], self.uart.gripper])
                self.wait_for_arrival(request)

                with self.camera.lock:
                    self.camera.last_detected_sweet_potato = []

                # Update current task counters
                current_tasks[0][1] -= 1
                if current_tasks[0][1] <= 0:
                    print(f"[DEMO] Task complete for fixed bag: {target_bag_pos}")
                    current_tasks.pop(0)

            print("\n=== [DEMO MODE] FINISHED. RETURNING HOME ===")
            self.uart.send_data([request, 0, 0, 0, 90])

# ===================================
# Camera detection thread
# ===================================
class CameraDetect(threading.Thread):
    def __init__(self, engine_path, mapping, enable_display=True):
        super().__init__(daemon=True)
        
        # ---------------- Camera init ----------------
        self.pipeline = (
        "v4l2src device=/dev/video0 ! "
        "image/jpeg, width=640, height=480, framerate=30/1 ! "
        "jpegdec ! videoconvert ! video/x-raw, format=BGR ! appsink drop=true"
        )
        self.cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
        print("Hardware Driver successfully opened.")

        # ---------------- External objects ----------------
        self.mapping = mapping
        self.enable_display = enable_display
        self.all_bag_pixels = None
        self.last_detected_bags = []
        # self.last_detected_tissues = []
        self.last_detected_banana = []     
        self.last_detected_strawberry = []
        self.last_detected_sweet_potato = []

        # ---------------- Detection params ----------------
        self.INPUT_SIZE = 640
        self.IOU_THRESH = 0.45
        self.CONF_THRESH = 0.8
        self.classes = ["bag", "banana", "strawberry", "sweet potato"]

        # ---------------- Camera calibration ----------------
        self.K = Camera_params["K"]
        self.dist = Camera_params["dist"]
        self.newK = Camera_params["newK"]

        # ---------------- Thread control ----------------
        # self.running = True
        self.running = False    
        self.draw_mask = False
        self.frame_queue = queue.Queue(maxsize=2)
        self.lock = threading.Lock()

        # Shared frame for display
        self.det_frame = None

        # ---------------- TensorRT Inference Init ----------------
        # Initialize the engine model
        self.model = YoLov5TRT(engine_path, self.classes, self.CONF_THRESH, self.IOU_THRESH)
        
        # Initialize time tracker for FPS calculation
        self.prev_time = time.time()

        # Display thread
        self.display_thread = None
        self.capture_thread = None

        # Others config
        self.cx = self.K[0, 2]
        self.cy = self.K[1, 2]        
        self.MIN_MASK_AREA = {"bag": 500, "banana": 150, "strawberry": 100, "sweet potato": 100}
        self.CLASS_COLORS = {"bag": (0, 0, 255), "banana": (0, 165, 255), "strawberry": (0, 255, 0), "sweet potato": (0, 255, 255)}
    
    # ==========================================================
    # Public control
    # ==========================================================
    def stop_camera(self):
        self.running = False
        self.cap.release()
        self.model.destroy()

    def start_camera(self):
        """Starts the log threads for capturing frames from the hardware"""
        if self.running:
            return
        self.running = True
        self.capture_thread = threading.Thread(target=self._capture_loop, daemon=True)
        self.capture_thread.start()

    def _capture_loop(self):
        print("[CAMERA] Capture loop started.")
        while self.running:
            if self.frame_queue.full():
                self.cap.grab()
                time.sleep(0.005)
                continue

            ret, frame = self.cap.read()
            if not ret:
                time.sleep(0.005)
                continue
            
            self.frame_queue.put(frame)
            
        self.cap.release()
        print("[CAMERA] Capture loop stopped.")

    def start_display(self):
        if not self.enable_display:
            return
        
        self.display_thread = threading.Thread(
            target=self._display_loop,
            daemon=True
        )
        self.display_thread.start()

    def _display_loop(self):
        print("[DISPLAY] Display loop started.")
        if self.enable_display:
            cv2.namedWindow("FarmBot Vision", cv2.WINDOW_NORMAL)

        while self.running:
            try:
                frame = self.frame_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            
            # Undistort
            # frame = cv2.undistort(frame, self.K, self.dist, None, self.newK)

            # Detect
            draw = self.infer_and_detect(frame)

            if self.enable_display and draw is not None:
                cv2.imshow("FarmBot Vision", draw)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False
                    break
                    
        if self.enable_display:
            cv2.destroyAllWindows()
        print("[DISPLAY] Display loop stopped.")

    # This function only use for returning the current label outside this class
    def get_current_detected_label(self):
        with self.lock:
            if self.all_bag_pixels and len(self.all_bag_pixels) > 0:
                return "bag"
            elif self.last_detected_banana and len(self.last_detected_banana) > 0:
                return "banana"
            elif self.last_detected_strawberry and len(self.last_detected_strawberry) > 0:
                return "strawberry"
            elif self.last_detected_sweet_potato and len(self.last_detected_sweet_potato) > 0:
                return "sweet potato"
            return None

    # Detection pipeline function
    def is_real_bbox(self, x, y, w, h, frame_w=640, frame_h=480, margin=15):
        # Calculate max boundaries
        x_min = x
        y_min = y
        x_max = x + w
        y_max = y + h
        
        # Check if any side is within the margin of the frame edges
        if (x_min <= margin or 
            y_min <= margin or 
            x_max >= (frame_w - margin) or 
            y_max >= (frame_h - margin)):
            return False # Touching edge (Unsafe)
            
        return True # Inside safe zone

    def get_obb_from_mask(self, raw_mask, min_area):
        # Return (u, v, long_side, short_side, box_points) of the largest contour, or None
        if raw_mask is None or raw_mask.size == 0:
            return None
        mask_gray = (raw_mask * 255).astype(np.uint8) if raw_mask.max() <= 1 else raw_mask.astype(np.uint8)
        mask_clean = cv2.morphologyEx(mask_gray, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > min_area]
        if not contours:
            return None
        rect = cv2.minAreaRect(max(contours, key=cv2.contourArea))
        (u, v), (w, h), _ = rect
        
        return float(u), float(v), float(max(w, h)), float(min(w, h)), np.int0(cv2.boxPoints(rect))
    
    def get_object_size_mm(self, bbox):
        if bbox is None or len(bbox) < 4:
            print("[SIZE] Invalid bbox provided.")
            return 0, 0

        # Convert the two diagonal corners of the bbox to world coordinates (mm)
        # Using your existing pixel_to_world logic
        point_min = self.mapping.pixel_to_world(bbox[0], bbox[1]) # Top-left
        point_max = self.mapping.pixel_to_world(bbox[2], bbox[3]) # Bottom-right

        # The size is the absolute difference between these world coordinates
        # point_min and point_max are already (x, y) relative to center_mm
        width_mm = abs(point_max[0] - point_min[0])
        height_mm = abs(point_max[1] - point_min[1])

        # Return rounded values for easier calculation
        return round(float(width_mm), 2), round(float(height_mm), 2)
    
    def clear_tissue_detections(self):
        with self.lock:
            self.last_detected_banana = []
            self.last_detected_strawberry = []
            self.last_detected_sweet_potato = []

    def get_tissue_target(self):
        with self.lock:
            for label, items in (("banana", self.last_detected_banana),
                                 ("strawberry", self.last_detected_strawberry),
                                 ("sweet potato", self.last_detected_sweet_potato)):
                if items:
                    return label, items[0]['size']
        return None, None
    
    def infer_and_detect(self, frame):
        # The external model automatically draws masks and bboxes onto the raw frame
        batch_results, infer_time, boxes, masks = self.model.infer([frame], self.draw_mask)
        
        # Extract the processed frame containing standard AI overlays
        draw = batch_results[0]
	
        cx_i, cy_i = int(self.cx), int(self.cy)
        cv2.circle(draw, (cx_i, cy_i), 5, (0, 0, 255), -1)
        h_frame, w_frame = frame.shape[:2]
        is_real_bbox = False
        # self.all_bag_pixels = []    # List of all bag positions (pixel)
        local_bag_pixels = []
        bags_bboxes_mm = []         # List for separated bag data
        # tissues_bboxes_mm = []      # List for separated tissue data
        banana_bboxes_mm = []
        strawberry_bboxes_mm = []
        sweet_potato_bboxes_mm = []
        detections = {"bag": bags_bboxes_mm, "banana": banana_bboxes_mm, "strawberry": strawberry_bboxes_mm, "sweet potato": sweet_potato_bboxes_mm}
        
        # Structure of each row in boxes: [x1, y1, x2, y2, confidence, class_id, ...]
        if boxes is not None and len(boxes) > 0:
            for idx, box in enumerate(boxes):
                x1_b, y1_b, x2_b, y2_b = box[:4]
                class_id = int(box[5])
                
                # Boundary safety check for class indices
                if class_id >= len(self.classes):
                    continue
                    
                label = self.classes[class_id]

                # Reconstruct standard width, height, and center coordinate configurations
                x, y, w, h = int(x1_b), int(y1_b), int(x2_b - x1_b), int(y2_b - y1_b)
                u = (x * 2 + w) // 2
                v = (y * 2 + h) // 2

                # Calculate real-world dimensional metrics (mm) utilizing the preserved function
                obj_w_mm, obj_h_mm = self.get_object_size_mm([x1_b, y1_b, x2_b, y2_b])
                size_text = f"{obj_w_mm}x{obj_h_mm}mm"

                # Render object physical dimension values on the display interface
                #cv2.putText(draw, size_text, (x, y - 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

                # Process the growth container unit ("sweet potato" represents the bag target)
                if not self.is_real_bbox(x, y, w, h, w_frame, h_frame):
                    continue   

                # Default: axis-aligned bbox, replaced by the OBB when the mask is usable
                u_final, v_final, w_px, h_px = float(u), float(v), float(w), float(h)
                if masks is not None and len(masks) > idx:
                    obb = self.get_obb_from_mask(masks[idx], self.MIN_MASK_AREA.get(label, 100))
                    if obb is not None:
                        u_final, v_final, w_px, h_px, box_points = obb
                        cv2.drawContours(draw, [box_points], 0, self.CLASS_COLORS[label], 2)

                # detections[label].append({
                #     'center': (u_final, v_final),
                #     'size_px': (w_px, h_px),
                #     'bbox': [x1_b, y1_b, x2_b, y2_b],
                #     'size': (obj_w_mm, obj_h_mm)
                # })

                height_mm = None          
                if label == "bag":
                    local_bag_pixels.append((u_final, v_final))
                    is_real_bbox = True
                    # Estimate depth (camera-to-bag distance) via ray-casting
                    depth_h = self.mapping.estimate_depth_from_bbox(w_px, h_px)
                    p_world = self.mapping.pixel_to_world_3d(u_final, v_final, depth_h)

                    # Back-derive real length/width (mm) from pixel size + estimated depth
                    fx, fy = self.K[0, 0], self.K[1, 1]
                    length_mm = w_px * depth_h / fx
                    width_mm = h_px * depth_h / fy
                    height_mm = -(float(self.mapping.C_robot[2]) + float(p_world[2]))

                detections[label].append({
                    'center': (u_final, v_final),
                    'size_px': (w_px, h_px),
                    'bbox': [x1_b, y1_b, x2_b, y2_b],
                    'size': (obj_w_mm, obj_h_mm),
                    'height_mm': height_mm
                })

                cv2.circle(draw, (int(u_final), int(v_final)), 5, self.CLASS_COLORS[label], -1)
                cv2.line(draw, (int(self.cx), int(self.cy)), (int(u_final), int(v_final)), (0, 255, 255), 2)

        with self.lock:
            self.all_bag_pixels = local_bag_pixels
            self.last_detected_bags = bags_bboxes_mm
            self.last_detected_banana = banana_bboxes_mm
            self.last_detected_strawberry = strawberry_bboxes_mm
            self.last_detected_sweet_potato = sweet_potato_bboxes_mm

                  
        if is_real_bbox and self.all_bag_pixels:
            for i, item in enumerate(bags_bboxes_mm):
                u, v = item['center']
                w_px, h_px = item['size_px']

                # Estimate depth (camera-to-bag distance) via ray-casting
                depth_h = self.mapping.estimate_depth_from_bbox(w_px, h_px)
                p_world = self.mapping.pixel_to_world_3d(u, v, depth_h)

                # Back-derive real length/width (mm) from pixel size + estimated depth
                fx, fy = self.K[0, 0], self.K[1, 1]
                length_mm = w_px * depth_h / fx
                width_mm = h_px * depth_h / fy
                height_mm = -(float(self.mapping.C_robot[2]) + float(p_world[2]))

                # Real-world offset (mm) from camera optical center to bag center, robot-aligned axes
                dx, dy, dz = float(p_world[0]), float(p_world[1]), float(p_world[2])
    
                # Draw dimension + offset info near top-left of frame
                y_offset = 70 + (i * 30)
                text_info = f"Bag-{i+1}: {length_mm:.1f}x{width_mm:.1f}x{height_mm:.1f}mm"
                cv2.putText(draw, text_info, (20, y_offset), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)

                # Draw compact size label right next to the bag center
                cv2.putText(draw, f"dX={dx:.1f} dY={dy:.1f} dZ={dz:.1f}",
                            (int(u) + 8, int(v) + 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
                    
        # Safely pipe structural frames data to global thread monitoring attributes
        # with self.lock:
        #     self.last_detected_bags = bags_bboxes_mm
        #     # self.last_detected_tissues = tissues_bboxes_mm
        #     self.last_detected_strawberry = strawberry_bboxes_mm
        #     self.last_detected_sweet_potato = sweet_potato_bboxes_mm
        
        # Reset relative tracking coordinate storage if data becomes unstable
        # if not is_real_bbox:
        #     with self.mapping.lock:
        #         self.mapping.camera_bag_mm = np.array([np.nan, np.nan], dtype=np.float32)

        # Calculate System FPS and Overlay performance text onto the frame
        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        fps = 1.0 / time_diff if time_diff > 0 else 0.0
        self.prev_time = curr_time

        # Display time of FPS and latency
        cv2.putText(draw, f"FPS: {fps:.1f} | Infer: {infer_time*1000:.1f}ms", (20, 40), 1, 1.5, (0, 255, 0), 2)

        return draw
    
