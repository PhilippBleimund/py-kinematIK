from typing import Optional
import numpy as np
import math

import pinocchio as pin

from scipy.spatial.transform import Rotation as Rot

def inverse_kin_pos_multi_pinocchio(
    model: pin.Model,
    data: pin.Data,
    frame_ids: list[int],
    target_pos: np.ndarray,
    q0: np.ndarray | None = None,
    active_v: np.ndarray | None = None,
    max_iter: int = 50,
    damping: float = 0.01,
    max_step: float = 0.1,
    tol: float = 1e-4,
) -> tuple[np.ndarray, bool]:
    """
    Position-only IK for several end effectors (e.g. the 6 feet of a hexapod).

    parameters:
        model, data: pinocchio model and data of the whole robot
        frame_ids:   end-effector frame ids, one per target
        target_pos:  (len(frame_ids) x 3) desired positions in the world frame
        q0:          [Optional] start configuration, defaults to pin.neutral(model).
                     For a free flyer this includes the base pose, which is kept as is
                     when active_v excludes it.
        active_v:    [Optional] indices into the velocity vector (0..nv-1) that may move.
                     Use np.arange(6, model.nv) to freeze a floating base.
                     Default: all joints.
    returns:
        q:       configuration (model.nq,)
        success: True if every foot error is below tol
    """
    target_pos = np.asarray(target_pos, dtype=float).reshape(-1, 3)
    n_ee = len(frame_ids)
    assert target_pos.shape[0] == n_ee, "One target position per frame id"

    q = pin.neutral(model) if q0 is None else np.array(q0, dtype=float)
    active_v = np.arange(model.nv) if active_v is None else np.asarray(active_v, dtype=int)

    success = False
    for _ in range(max_iter):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)

        # stacked error (3N,)
        errors = np.concatenate([
            target_pos[i] - data.oMf[fid].translation
            for i, fid in enumerate(frame_ids)
        ])

        # converged only if every single foot is within tolerance
        if np.all(np.linalg.norm(errors.reshape(n_ee, 3), axis=1) < tol):
            success = True
            break

        # stacked position Jacobian (3N x n_active), world-aligned
        pin.computeJointJacobians(model, data, q)
        J = np.vstack([
            pin.getFrameJacobian(
                model, data, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED
            )[:3]
            for fid in frame_ids
        ])[:, active_v]

        # damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 error
        dq_active = J.T @ np.linalg.solve(
            J @ J.T + damping**2 * np.eye(3 * n_ee), errors
        )

        # clamp step size
        step_norm = np.linalg.norm(dq_active)
        if step_norm > max_step:
            dq_active *= max_step / step_norm

        # scatter into the full velocity vector and integrate
        dq = np.zeros(model.nv)
        dq[active_v] = dq_active
        q = pin.integrate(model, q, dq)

    # clip joint limits only. Skip the free flyer (7 q entries), whose "limits"
    # are meaningless and would corrupt the quaternion.
    q_start = 7 if model.joints[1].nq == 7 else 0
    q[q_start:] = np.clip(
        q[q_start:],
        model.lowerPositionLimit[q_start:],
        model.upperPositionLimit[q_start:],
    )

    return q, success

class RobotArm:
    def __init__(self) -> None:
        self.links = []
        self.fixed_links = set()

    def add_revolve_link(self, theta: float, alpha: float, a: float, d: float):
        """
        Adds the link with the given parameters to kinematic structure of the leg.
        parameters:
            theta, alpha, a, d: Denavit-Hartenberg pararemters
        """
        # create dh-matrix
        def dh_matrix(phi):
            cos = math.cos(theta + phi)
            sin = math.sin(theta + phi)
            cos_a = math.cos(alpha)
            sin_a = math.sin(alpha)
            return np.array([[cos, -sin * cos_a, sin * sin_a, a * cos],
                             [sin, cos * cos_a, -cos * sin_a, a * sin],
                             [0, sin_a, cos_a, d],
                             [0, 0, 0, 1]])
        self.links.append(dh_matrix)

    def add_fixed_link(self, theta: float, alpha: float, a: float, d: float):
        """
        Adds the link with the given parameters to kinematic structure of the leg.
        parameters:
            theta, alpha, a, d: Denavit-Hartenberg pararemters
        """
        # create dh-matrix
        cos = math.cos(theta)
        sin = math.sin(theta)
        cos_a = math.cos(alpha)
        sin_a = math.sin(alpha)
        transform = np.array([[cos, -sin * cos_a, sin * sin_a, a * cos],
                              [sin, cos * cos_a, -cos * sin_a, a * sin],
                              [0, sin_a, cos_a, d],
                              [0, 0, 0, 1]])
        self.links.append((lambda T: lambda _: T)(transform))
        self.fixed_links.add(len(self.links) - 1)

    def _jacobian(self, dh_matrices):
        """
        dh_matrices: list of 4x4 transforms T_0i (frame 0 to frame i)
                     First entry T_00 = Identity (base frame)
        Returns: 6xn Jacobian
        """
        n = len(dh_matrices) - 1  # number of joints
        T_0n = dh_matrices[-1]
        p_e = T_0n[:3, 3]

        # Only compute columns for actuated joints
        actuated = [i for i in range(n) if i not in self.fixed_links]
        J = np.zeros((6, len(actuated)))

        for col, i in enumerate(actuated):
            T_0i = dh_matrices[i]
            z_i = T_0i[:3, 2]
            p_i = T_0i[:3, 3]
            J[:3, col] = np.cross(z_i, p_e - p_i)
            J[3:, col] = z_i

        return J

    def _expand_angles(self, angles: np.ndarray) -> np.ndarray:
        """wrapper function to expand the user given angles to an usable format. Fixed links are assigned an zero angle."""
        actuated = np.array([i for i in range(len(self.links)) if i not in self.fixed_links])

        assert len(angles) == len(
            actuated),  "There must be the same number of angles as revolut joints"

        expanded = np.zeros(len(self.links))
        expanded[actuated] = angles
        return expanded

    def _forward_kin(self, phi: np.ndarray) -> np.ndarray:
        """
        calculates the position of the endeffector.

        returns:
            T: 4x4 homogenous array
        """
        assert len(phi) == len(self.links) - \
            len(self.fixed_links),  "There must be the same number of angles as revolut joints"
        phi_ex = self._expand_angles(phi)
        T = np.eye(4)
        for link, p in zip(self.links, phi_ex):
            T = T @ link(p)
        return T

    def _forward_kin_chain(self, phi: np.ndarray) -> list[np.ndarray]:
        """
        calculates the position for each joint.

        returns:
            T: nx4x4 list of homogenous arrays
        """
        assert len(phi) == len(self.links) - \
            len(self.fixed_links), "There must be the same number of angles as revolut joints"
        phi_ex = self._expand_angles(phi)
        T = []
        T.append(np.eye(4))
        for link, p in zip(self.links, phi_ex):
            T.append(T[-1] @ link(p))
        return T

    def _inverse_kin_pos(self, endeffector_pos: np.ndarray, curr_angle: Optional[np.ndarray] = None) -> np.ndarray:
        """
        calculates the angles for each joint that are needed to reach an given position.

        parameters:
            endeffector_pos: The position the endeffector should approach. Given in the base koordinate system
            curr_angle: [Optional] The current angle of each joint. Uses this as its starting point
        returns:
            angles: array with the angles for the joints in [-pi,pi] format
        """
        max_iter = 50
        damping = 0.01
        max_step = 0.1
        tol = 1e-4

        actuated = np.array([i for i in range(len(self.links)) if i not in self.fixed_links])

        if curr_angle is None:
            curr_angle = np.zeros(len(self.links))
        else:
            curr_angle = self._expand_angles(curr_angle)

        for i in range(max_iter):
            T_curr = self._forward_kin_chain(curr_angle[actuated])
            curr_pos = T_curr[-1][:3, 3]
            pos_error = endeffector_pos - curr_pos

            if np.linalg.norm(pos_error) < tol:
                break

            J_full = self._jacobian(T_curr)
            J_pos = J_full[:3, :]

            # Damped least squares: J^T (J J^T + lambda^2 I)^-1
            JJT = J_pos @ J_pos.T
            delta_angles = J_pos.T @ np.linalg.solve(
                JJT + damping**2 * np.eye(3), pos_error
            )

            # Clamp step size
            step_norm = np.linalg.norm(delta_angles)
            if step_norm > max_step:
                delta_angles *= max_step / step_norm

            # Clamp to [-pi, pi]
            angles = curr_angle[actuated] + delta_angles
            curr_angle[actuated] = np.arctan2(np.sin(angles), np.cos(angles))

        return curr_angle[actuated]

    def _inverse_kin_ori(self, endeffector_pos: np.ndarray, endeffector_orientation: Optional[np.ndarray] = None, curr_angle: Optional[np.ndarray] = None) -> np.ndarray:
        """
        calculates the angles for each joint that are needed to reach an given position.

        parameters:
            endeffector_pos: The position the endeffector should approach. Given in the base koordinate system
            endeffector_angle: The desired angle from wich the endeffector_pos should be approached. Given in euler angles
            curr_angle: [Optional] The current angle of each joint. Uses this as its starting point
        returns:
            angles: array with the angles for the joints in [-pi,pi] format
        """
        max_iter = 50
        damping = 0.01
        max_step = 0.1
        tol = 1e-4

        actuated = np.array([i for i in range(len(self.links)) if i not in self.fixed_links])

        if curr_angle is None:
            curr_angle = np.zeros(len(self.links))
        else:
            curr_angle = self._expand_angles(curr_angle)

        target_orientation = Rot.from_euler("xyz", endeffector_orientation)

        for i in range(max_iter):
            transforms = self._forward_kin_chain(curr_angle[actuated])
            T_curr = transforms[-1]
            curr_pos = T_curr[:3, 3]
            curr_orientation = Rot.from_matrix(T_curr[:3, :3])

            pos_error = endeffector_pos - curr_pos
            orientation_error = (target_orientation * curr_orientation.inv()).as_rotvec()
            error = np.concatenate((pos_error, orientation_error))

            if np.linalg.norm(pos_error) < tol and np.linalg.norm(orientation_error) < tol:
                return np.arctan2(np.sin(curr_angle), np.cos(curr_angle))

            J = self._jacobian(transforms)

            # Damped least squares: J^T (J J^T + lambda^2 I)^-1
            JJT = J @ J.T
            delta_angles = J.T @ np.linalg.solve(
                JJT + damping**2 * np.eye(6), error
            )

            # Clamp step size
            step_norm = np.linalg.norm(delta_angles)
            if step_norm > max_step:
                delta_angles *= max_step / step_norm

            # Clamp to [-pi, pi]
            angles = curr_angle[actuated] + delta_angles
            curr_angle[actuated] = np.arctan2(np.sin(angles), np.cos(angles))

        return curr_angle[actuated]

    def forward_kin(self, phi: np.ndarray, full=False) -> np.ndarray:
        if full == True:
            transforms = self._forward_kin_chain(phi)
            positions = np.array([t[:3, 3] for t in transforms])
            rotations = np.array([Rot.from_matrix(t[:3, :3]).as_euler("xyz") for t in transforms])
            return positions, rotations
        else:
            T = self._forward_kin(phi)
            return T[:3, 3], Rot.from_matrix(T[:3, :3]).as_euler("xyz")

    def inverse_kin(self, endeffector_pos, endeffector_orientation=None, curr_angle=None) -> np.ndarray:
        if endeffector_orientation is not None:
            return self._inverse_kin_ori(endeffector_pos, endeffector_orientation, curr_angle=curr_angle)
        else:
            return self._inverse_kin_pos(endeffector_pos, curr_angle=curr_angle)

