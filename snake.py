"""
snake.py

A Pygame Snake environment for TQPER training.

State (12 dimensions):
    0-3: danger flags for UP, DOWN, LEFT, RIGHT
    4-7: current direction one-hot (UP, DOWN, LEFT, RIGHT)
    8-11: fruit is UP, DOWN, LEFT, RIGHT of the snake head

Actions:
    0: UP
    1: DOWN
    2: LEFT
    3: RIGHT

Rewards:
    Eat fruit: +5.0
    Hit wall or self: -5.0
    Safe move that decreases Manhattan distance to fruit: +0.1
    Safe move that increases or preserves Manhattan distance: -0.15

When fruit is eaten or a collision occurs, the distance reward is not added.
"""

import random
import numpy as np
import pygame


class SnakeGame:
    UP = 0
    DOWN = 1
    LEFT = 2
    RIGHT = 3

    DIRECTIONS = {
        UP: (0, -1),
        DOWN: (0, 1),
        LEFT: (-1, 0),
        RIGHT: (1, 0),
    }

    OPPOSITE = {
        UP: DOWN,
        DOWN: UP,
        LEFT: RIGHT,
        RIGHT: LEFT,
    }

    STATE_SIZE = 12
    ACTION_SIZE = 4

    def __init__(
        self,
        grid_width=20,
        grid_height=20,
        cell_size=25,
        render=False,
        fps=12,
    ):
        self.grid_width = int(grid_width)
        self.grid_height = int(grid_height)
        self.cell_size = int(cell_size)
        self.render_enabled = bool(render)
        self.fps = int(fps)

        self.window_width = self.grid_width * self.cell_size
        self.window_height = self.grid_height * self.cell_size

        self._pygame_initialized = False
        self.screen = None
        self.clock = None
        self.font = None

        if self.render_enabled:
            self._init_pygame()

        self.reset()

    def _init_pygame(self):
        if not self._pygame_initialized:
            pygame.init()
            pygame.display.set_caption("DQN Snake")
            self.screen = pygame.display.set_mode(
                (self.window_width, self.window_height + 45)
            )
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 22)
            self._pygame_initialized = True

    def reset(self):
        cx = self.grid_width // 2
        cy = self.grid_height // 2

        # Head is the first element. The initial direction is RIGHT.
        self.snake = [
            (cx, cy),
            (cx - 1, cy),
            (cx - 2, cy),
        ]
        self.direction = self.RIGHT
        self.score = 0
        self.steps = 0
        self.done = False
        self._place_fruit()

        return self.get_state()

    def _place_fruit(self):
        empty_cells = [
            (x, y)
            for x in range(self.grid_width)
            for y in range(self.grid_height)
            if (x, y) not in self.snake
        ]

        if not empty_cells:
            self.fruit = None
            self.done = True
            return

        self.fruit = random.choice(empty_cells)

    def _next_head(self, direction):
        dx, dy = self.DIRECTIONS[direction]
        head_x, head_y = self.snake[0]
        return head_x + dx, head_y + dy

    def _is_collision(self, position, will_eat=False):
        x, y = position

        if (
            x < 0
            or x >= self.grid_width
            or y < 0
            or y >= self.grid_height
        ):
            return True

        # If the snake does not eat, its tail moves away during this step.
        body_to_check = self.snake if will_eat else self.snake[:-1]
        return position in body_to_check

    def _is_danger(self, direction):
        # Direct reversal is not a legal action for a snake of length > 1.
        if (
            len(self.snake) > 1
            and direction == self.OPPOSITE[self.direction]
        ):
            return True

        next_position = self._next_head(direction)
        will_eat = next_position == self.fruit
        return self._is_collision(next_position, will_eat=will_eat)

    def get_state(self):
        head_x, head_y = self.snake[0]
        fruit_x, fruit_y = self.fruit if self.fruit is not None else (head_x, head_y)

        danger = [
            float(self._is_danger(self.UP)),
            float(self._is_danger(self.DOWN)),
            float(self._is_danger(self.LEFT)),
            float(self._is_danger(self.RIGHT)),
        ]

        direction_one_hot = [
            float(self.direction == self.UP),
            float(self.direction == self.DOWN),
            float(self.direction == self.LEFT),
            float(self.direction == self.RIGHT),
        ]

        fruit_direction = [
            float(fruit_y < head_y),  # fruit is UP
            float(fruit_y > head_y),  # fruit is DOWN
            float(fruit_x < head_x),  # fruit is LEFT
            float(fruit_x > head_x),  # fruit is RIGHT
        ]

        return np.asarray(
            danger + direction_one_hot + fruit_direction,
            dtype=np.float32,
        )

    def step(self, action):
        if self.done:
            return self.get_state(), 0.0, True, {
                "score": self.score,
                "reason": "episode_already_done",
            }

        action = int(action)
        if action not in self.DIRECTIONS:
            raise ValueError(f"Invalid action {action}; expected 0, 1, 2, or 3.")

        # Ignore an immediate reverse command rather than allowing a
        # 180-degree turn into the snake's neck.
        if (
            len(self.snake) > 1
            and action == self.OPPOSITE[self.direction]
        ):
            action = self.direction

        old_head = self.snake[0]
        old_distance = abs(old_head[0] - self.fruit[0]) + abs(
            old_head[1] - self.fruit[1]
        )

        new_head = self._next_head(action)
        will_eat = new_head == self.fruit

        if self._is_collision(new_head, will_eat=will_eat):
            self.done = True
            self.steps += 1
            return self.get_state(), -5.0, True, {
                "score": self.score,
                "reason": "collision",
                "collision": True,
                "ate_fruit": False,
            }

        self.direction = action
        self.snake.insert(0, new_head)
        self.steps += 1

        if will_eat:
            self.score += 1
            self._place_fruit()

            if self.fruit is None:
                self.done = True

            return self.get_state(), 5.0, self.done, {
                "score": self.score,
                "reason": "ate_fruit",
                "collision": False,
                "ate_fruit": True,
            }

        # Normal movement: remove the tail and calculate the shaping reward.
        self.snake.pop()

        new_distance = abs(new_head[0] - self.fruit[0]) + abs(
            new_head[1] - self.fruit[1]
        )

        reward = 0.1 if new_distance < old_distance else -0.15

        return self.get_state(), reward, False, {
            "score": self.score,
            "reason": "closer" if reward > 0 else "farther_or_equal",
            "collision": False,
            "ate_fruit": False,
            "old_distance": old_distance,
            "new_distance": new_distance,
        }

    def render(self):
        if not self.render_enabled:
            return

        self._init_pygame()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.close()
                return

        self.screen.fill((25, 25, 25))

        # Draw grid cells.
        for x, y in self.snake:
            rect = pygame.Rect(
                x * self.cell_size,
                y * self.cell_size,
                self.cell_size,
                self.cell_size,
            )
            pygame.draw.rect(self.screen, (40, 190, 90), rect)
            pygame.draw.rect(self.screen, (20, 70, 40), rect, 1)

        if self.fruit is not None:
            fruit_rect = pygame.Rect(
                self.fruit[0] * self.cell_size + 3,
                self.fruit[1] * self.cell_size + 3,
                self.cell_size - 6,
                self.cell_size - 6,
            )
            pygame.draw.ellipse(self.screen, (220, 55, 55), fruit_rect)

        info_y = self.grid_height * self.cell_size
        pygame.draw.rect(
            self.screen,
            (35, 35, 35),
            (0, info_y, self.window_width, 45),
        )
        text = self.font.render(
            f"Score: {self.score}    Steps: {self.steps}",
            True,
            (245, 245, 245),
        )
        self.screen.blit(text, (10, info_y + 10))

        pygame.display.flip()
        self.clock.tick(self.fps)

    def close(self):
        if self._pygame_initialized:
            pygame.display.quit()
            pygame.quit()
            self._pygame_initialized = False
            self.screen = None
            self.clock = None
            self.font = None


if __name__ == "__main__":
    # Run this file directly to play a keyboard-controlled game.
    game = SnakeGame(render=True, fps=10)
    key_to_action = {
        pygame.K_UP: SnakeGame.UP,
        pygame.K_DOWN: SnakeGame.DOWN,
        pygame.K_LEFT: SnakeGame.LEFT,
        pygame.K_RIGHT: SnakeGame.RIGHT,
    }

    running = True
    selected_direction = game.direction

    while running and not game.done:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN and event.key in key_to_action:
                selected_direction = key_to_action[event.key]

        if running and not game.done:
            _, _, _, _ = game.step(selected_direction)
            game.render()

    game.close()
