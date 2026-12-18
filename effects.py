from dataclasses import dataclass
import math
import random

import cv2
import numpy as np


@dataclass
class Particle:
    x: float
    y: float
    vx: float
    vy: float
    size: float
    life: float
    duration: float
    angle: float
    element: str


class Effects:
    def __init__(self):
        self.particles = []
        self.credit = 0.0

    def emit(self, element, center, size, now, dt, aim=0):
        x, y = center
        self.credit += min(dt, 0.05) * (230 if element == "FIRE" else 145)
        count = int(self.credit)
        self.credit -= count
        for _ in range(count):
            scale = size / 68
            if element == "FIRE":
                angle = aim + random.uniform(-0.24, 0.24)
                radius = random.uniform(0, 0.12) * size
                speed = random.uniform(180, 420)
                vx, vy = math.cos(angle) * speed, math.sin(angle) * speed
                life, particle_size = random.uniform(0.15, 0.34), random.uniform(5, 15)
            else:
                angle = now * 8 + random.uniform(-0.45, 0.45)
                radius = size * random.uniform(0.72, 1.05)
                vx, vy = -math.sin(angle) * 115, math.cos(angle) * 85
                life, particle_size = random.uniform(0.22, 0.46), random.uniform(7, 17)
            self.particles.append(Particle(
                x + math.cos(angle) * radius, y + math.sin(angle) * radius,
                vx * scale, vy * scale, particle_size * scale, life, life, angle, element,
            ))

    def draw_fire(self, frame, tip, size, aim, now):
        forward = np.array((math.cos(aim), math.sin(aim)))
        side = np.array((-forward[1], forward[0]))
        length = size * (1.95 + 0.2 * math.sin(now * 34))
        origin = np.asarray(tip)
        silhouette = np.array([
            (0, -0.06), (0.14, -0.25), (0.5, -0.32), (0.41, -0.17),
            (0.78, -0.22), (0.69, -0.1), (1, 0), (0.63, 0.12),
            (0.8, 0.25), (0.4, 0.18), (0.47, 0.33), (0.16, 0.24), (0, 0.06),
        ])
        for width, reach, color in (
            (1.08, 1.03, (28, 25, 105)),
            (0.87, 1.0, (25, 77, 251)),
            (0.56, 0.84, (62, 172, 255)),
            (0.28, 0.62, (160, 239, 255)),
        ):
            vertices = origin + silhouette[:, :1] * forward * length * reach
            vertices += silhouette[:, 1:] * side * size * width
            cv2.fillPoly(frame, [np.rint(vertices).astype(np.int32)], color, cv2.LINE_AA)
        cv2.circle(frame, tuple(np.rint(origin).astype(int)), max(2, round(size * 0.095)),
                   (214, 250, 255), -1, cv2.LINE_AA)

    def draw_wind(self, frame, center, size, now):
        for ring in range(3):
            phase = now * (5.4 + ring * 0.8) + ring * math.tau / 3
            radius = size * (1.08 + ring * 0.21)
            angles = np.linspace(phase - 1.6, phase, 18)
            tilt = (ring - 1) * 0.55
            x, y = np.cos(angles) * radius, np.sin(angles) * radius * 0.45
            arc = np.column_stack((center[0] + x * math.cos(tilt) - y * math.sin(tilt),
                                   center[1] + x * math.sin(tilt) + y * math.cos(tilt)))
            arc = np.rint(arc).astype(np.int32)
            for i, (start, end) in enumerate(zip(arc, arc[1:]), 1):
                strength = i / (len(arc) - 1)
                width = max(1, round(size * 0.075 * strength))
                cv2.line(frame, tuple(start), tuple(end), (95, 145, 98), width + 2, cv2.LINE_AA)
                cv2.line(frame, tuple(start), tuple(end), (213, 255, 222), width, cv2.LINE_AA)

    def draw_ice(self, frame, points, size, now):
        landmarks = np.rint(points).astype(np.int32)
        hull = cv2.convexHull(landmarks)
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        cv2.fillConvexPoly(mask, hull, 255)
        edge = max(2, round(size * 0.09))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * edge + 1, 2 * edge + 1))
        mask = cv2.dilate(mask, kernel)
        coating = np.full_like(frame, (240, 153, 67))
        facets = (
            (0, 1, 5), (0, 5, 9), (0, 9, 13), (0, 13, 17),
            (1, 4, 5), (5, 6, 9), (6, 10, 9), (9, 10, 13),
            (10, 14, 13), (13, 14, 17), (14, 18, 17),
        )
        colors = ((255, 229, 177), (213, 133, 59), (255, 193, 105))
        for index, facet in enumerate(facets):
            triangle = landmarks[list(facet)]
            cv2.fillConvexPoly(coating, triangle, colors[index % len(colors)], cv2.LINE_AA)
            cv2.polylines(coating, [triangle], True, (255, 236, 196), 1, cv2.LINE_AA)
        rim = cv2.subtract(mask, cv2.erode(mask, np.ones((5, 5), dtype=np.uint8)))
        glint = round(235 + 20 * math.sin(now * 5))
        coating[rim != 0] = (255, glint, glint - 15)
        blended = cv2.addWeighted(frame, 0.24, coating, 0.76, 0)
        cv2.copyTo(blended, mask, frame)
        for i, landmark in enumerate((5, 10, 14, 17)):
            x, y = landmarks[landmark]
            pulse = max(0, math.sin(now * 6 + i * 1.8))
            if pulse > 0.25:
                span = max(2, round(size * 0.14 * pulse))
                cv2.line(frame, (x - span, y), (x + span, y), (255, 248, 230), 1, cv2.LINE_AA)
                cv2.line(frame, (x, y - span), (x, y + span), (255, 248, 230), 1, cv2.LINE_AA)

    def draw(self, frame, dt):
        if not self.particles:
            return
        dt = min(dt, 0.05)
        light = np.zeros_like(frame)
        height, width = frame.shape[:2]
        glow = np.zeros(((height + 1) // 2, (width + 1) // 2, 3), dtype=np.uint8)
        alive = []
        for p in self.particles:
            p.life -= dt
            if p.life <= 0:
                continue
            alive.append(p)
            p.x += p.vx * dt
            p.y += p.vy * dt
            fade = p.life / p.duration
            center = (round(p.x), round(p.y))
            size = max(1, round(p.size * (0.35 + 0.65 * fade)))
            if p.element == "FIRE":
                color = (8, int(45 + 180 * fade), 255)
                cv2.ellipse(light, center, (size, max(1, size // 2)), math.degrees(p.angle), 0, 360,
                            tuple(int(c * fade) for c in color), -1, cv2.LINE_AA)
            else:
                color = (218, 255, 220)
                tail = (round(p.x - p.vx * 0.18), round(p.y - p.vy * 0.18))
                cv2.line(light, tail, center, tuple(int(c * fade * 0.72) for c in color),
                         max(1, size // 5), cv2.LINE_AA)
            cv2.circle(glow, (center[0] // 2, center[1] // 2), size,
                       tuple(int(c * fade * 0.46) for c in color), -1, cv2.LINE_AA)
        self.particles = alive
        glow = cv2.GaussianBlur(glow, (0, 0), 4.5)
        cv2.add(frame, cv2.resize(glow, (width, height)), dst=frame)
        cv2.add(frame, light, dst=frame)
