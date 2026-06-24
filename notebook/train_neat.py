"""
train_neat.py — Evolui agente Flappy Bird com NEAT-Python

Instale: pip install neat-python

Uso:
    python train_neat.py                        # treina 300 gerações
    python train_neat.py --gens 500             # número customizado
"""
import os
import sys
import pickle
import random
import argparse
import neat
from game_engine import FlappyEnv, SCREEN_W, SCREEN_H, PIPE_GAP, BIRD_X

# ── Constantes─────────────────────────────────────────
MAX_FRAMES     = 5000   # frame cap por avaliação
FLAP_THRESHOLD = 0.6  


def get_vision(state):
    """
    Converte estado do jogo → entradas da rede neural.

      vision[0] = velY normalizada  → map(velY, -25, 25, -1, 1)
      vision[1] = proximidade cano  → map(dist, 0, maxDist, 1, 0)
      vision[2] = dist acima da abertura inferior  (0→1)
      vision[3] = dist abaixo da abertura superior (0→1)
    """
    bird_y, bird_vy, pipe_dist, gap_y = state

    # v0: velocidade vertical normalizada [-1, 1]
    v0 = max(-1.0, min(1.0, bird_vy / 15.0))

    # v1: quanto mais perto do cano, maior o valor
    max_dist = float(SCREEN_W - BIRD_X)
    v1 = 1.0 - max(0.0, min(1.0, pipe_dist / max_dist))

    # v2: distância acima da boca inferior (gap_y + PIPE_GAP/2)
    bottom_opening = gap_y + PIPE_GAP / 2.0
    v2 = max(0.0, min(1.0, max(0.0, bottom_opening - bird_y) / SCREEN_H))

    # v3: distância abaixo da boca superior (gap_y - PIPE_GAP/2)
    top_opening = gap_y - PIPE_GAP / 2.0
    v3 = max(0.0, min(1.0, max(0.0, bird_y - top_opening) / SCREEN_H))

    return [v0, v1, v2, v3]


def eval_genome(genome, config, seed=None):
    """
    Avalia um único genoma jogando uma partida completa.
    Retorna o fitness: 1 + score² + lifespan/20
    """
    net = neat.nn.FeedForwardNetwork.create(genome, config)
    env = FlappyEnv()

    if seed is not None:
        random.seed(seed)

    state    = env.reset()
    done     = False
    lifespan = 0

    while not done and lifespan < MAX_FRAMES:
        vision = get_vision(state)
        output = net.activate(vision)
        action = 1 if output[0] > FLAP_THRESHOLD else 0 
        state, _, done = env.step(action)
        lifespan += 1

    return 1.0 + env.score ** 2 + lifespan / 20.0


class FlappyTrainer:
    """
    Gerencia a avaliação de genomas por geração.
    Todos os pássaros de uma geração enfrentam os mesmos canos —
    """
    def __init__(self):
        self.generation = 0

    def eval_genomes(self, genomes, config):
        self.generation += 1
        seed = 1000 + self.generation  # seed único por geração, igual para todos

        for genome_id, genome in genomes:
            genome.fitness = eval_genome(genome, config, seed=seed)


def run(config_path, n_generations=300, checkpoint=None):
    config = neat.Config(
        neat.DefaultGenome,
        neat.DefaultReproduction,
        neat.DefaultSpeciesSet,
        neat.DefaultStagnation,
        config_path
    )

    if checkpoint and os.path.exists(checkpoint):
        print(f'Retomando de {checkpoint}...')
        p = neat.Checkpointer.restore_checkpoint(checkpoint)
    else:
        p = neat.Population(config)

    trainer = FlappyTrainer()

    p.add_reporter(neat.StdOutReporter(True))
    stats = neat.StatisticsReporter()
    p.add_reporter(stats)
    p.add_reporter(neat.Checkpointer(
        generation_interval=10,
        filename_prefix='neat-checkpoint-'
    ))

    print(f'Iniciando NEAT — {n_generations} gerações, população {config.pop_size}')
    winner = p.run(trainer.eval_genomes, n_generations)

    with open('./modelo/best_genome.pkl', 'wb') as f:
        pickle.dump(winner, f)

    with open('./modelo/stats.pkl', 'wb') as f:
        pickle.dump(stats, f)

    print(f'\nMelhor genoma salvo → best_genome.pkl')
    print(f'Fitness: {winner.fitness:.1f}')
    print(f'Nós: {len(winner.nodes)}  |  Conexões: {len(winner.connections)}')
    return winner


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--gens',   type=int, default=300)
    parser.add_argument('--resume', type=str, default=None,
                        help='Checkpoint para retomar (ex: neat-checkpoint-50)')
    args = parser.parse_args()

    local_dir   = os.path.dirname(os.path.abspath(__file__))
    config_path = os.path.join(local_dir, 'neat_config.txt')
    run(config_path, n_generations=args.gens, checkpoint=args.resume)
