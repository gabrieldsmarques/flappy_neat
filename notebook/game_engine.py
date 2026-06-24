import random

SCREEN_W      = 400
SCREEN_H      = 600
GRAVITY       = 0.45
JUMP_VELOCITY = -7.5
PIPE_SPEED    = 3
PIPE_GAP      = 160
PIPE_INTERVAL = 80
BIRD_X        = 80
BIRD_RADIUS   = 14


class Bird:
    def __init__(self):
        self.y     = SCREEN_H // 2
        self.vy    = 0.0
        self.alive = True

    def jump(self):
        self.vy = JUMP_VELOCITY

    def update(self):
        self.vy += GRAVITY
        self.y  += self.vy
        if self.y - BIRD_RADIUS <= 0 or self.y + BIRD_RADIUS >= SCREEN_H - 50:
            self.alive = False

    @property
    def rect(self):
        r = BIRD_RADIUS
        return (BIRD_X - r, self.y - r, BIRD_X + r, self.y + r)


class Pipe:
    def __init__(self, x):
        self.x      = x
        self.gap_y  = random.randint(130, SCREEN_H - 130 - 50)
        self.passed = False

    def update(self):
        self.x -= PIPE_SPEED

    @property
    def top_rect(self):
        return (self.x - 26, 0, self.x + 26, self.gap_y - PIPE_GAP // 2)

    @property
    def bot_rect(self):
        return (self.x - 26, self.gap_y + PIPE_GAP // 2,
                self.x + 26, SCREEN_H)

    def collides(self, bird):
        bx1, by1, bx2, by2 = bird.rect
        for rx1, ry1, rx2, ry2 in (self.top_rect, self.bot_rect):
            if bx2 > rx1 and bx1 < rx2 and by2 > ry1 and by1 < ry2:
                return True
        return False


class FlappyEnv:
    def reset(self):
        self.bird  = Bird()
        self.pipes = []
        self.frame = 0
        self.score = 0
        self._next_pipe_in = PIPE_INTERVAL
        return self._state()

    def _next_pipe(self):
        for p in sorted(self.pipes, key=lambda p: p.x):
            if p.x + 26 > BIRD_X:
                return p
        return None

    def _state(self):
        p = self._next_pipe()
        if p is None:
            # Retorna estado com cano fictício longe
            return (float(self.bird.y), float(self.bird.vy),
                    float(SCREEN_W), float(SCREEN_H // 2))
        return (
            float(self.bird.y),
            float(self.bird.vy),
            float(p.x - BIRD_X),     # distância horizontal
            float(p.gap_y),           # centro vertical do vão
        )

    def step(self, action):
        if action == 1:
            self.bird.jump()

        self.frame += 1
        self._next_pipe_in -= 1

        if self._next_pipe_in <= 0:
            self.pipes.append(Pipe(SCREEN_W + 26))
            self._next_pipe_in = PIPE_INTERVAL

        for p in self.pipes:
            p.update()
            if not p.passed and p.x + 26 < BIRD_X:
                p.passed = True
                self.score += 1

        self.pipes = [p for p in self.pipes if p.x > -60]
        self.bird.update()

        for p in self.pipes:
            if p.collides(self.bird):
                self.bird.alive = False

        done   = not self.bird.alive
        reward = 1.0 if not done else -10.0
        return self._state(), reward, done
