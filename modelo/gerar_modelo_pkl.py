import os, sys, pickle, joblib, neat

BASE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(BASE)

genome_path = os.path.join(BASE, 'best_genome.pkl')
config_path = os.path.join(BASE, 'neat_config.txt')
out_path    = os.path.join(BASE, 'modelo.pkl')

config = neat.Config(
    neat.DefaultGenome, neat.DefaultReproduction,
    neat.DefaultSpeciesSet, neat.DefaultStagnation,
    config_path
)

with open(genome_path, 'rb') as f:
    genome = pickle.load(f)

bundle = {
    'genome':         genome,
    'config':         config,
    'flap_threshold': 0.6,
    'feature_names':  ['v0_vel_norm', 'v1_prox_cano', 'v2_acima_vao', 'v3_abaixo_vao'],
    'fitness':        genome.fitness,
    'n_nodes':        len(genome.nodes),
    'n_connections':  len(genome.connections),
}

joblib.dump(bundle, out_path)
print(f'modelo.pkl gerado em {out_path}')
print(f'  Fitness:    {genome.fitness}')
print(f'  Nós:        {len(genome.nodes)}')
print(f'  Conexões:   {len(genome.connections)}')
