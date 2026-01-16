import networkx as nx, random as rd, matplotlib.pyplot as plt, numpy as np, re
from collections import Counter, OrderedDict as OD
import json, datetime as dt
from sklearn.cluster import KMeans

# Config
DEV_PWR = {"router": 100, "switch": 50, "server": 120}
LINK_PWR, EMIT_FACTOR, ELEC_RATE = 0.15, 0.475, 27
CARBON_DATA = {"high": 450, "medium": 300, "low": 100, "solar": 50}
SCENARIOS = {
    "low": {"zipf": 1.3, "traffic": (100, 500), "cache": 40, "contents": 300},
    "normal": {"zipf": 1.5, "traffic": (500, 2000), "cache": 100, "contents": 1200},
    "high": {"zipf": 1.7, "traffic": (2000, 5000), "cache": 200, "contents": 2500},
    "special": {"zipf": 1.9, "traffic": (5000, 20000), "cache": 300, "contents": 4000}
}


class LRUCache:
    def __init__(self, cap):
        self.cap, self.cache = cap, OD()

    def access(self, c):
        if c in self.cache: self.cache.move_to_end(c); return True
        return False

    def insert(self, c):
        if len(self.cache) >= self.cap: self.cache.popitem(last=False)
        self.cache[c] = dt.datetime.now()


class HierarchicalCache:
    def __init__(self, G, edge=10, reg=20, core=30):
        self.G, self.edge_sz, self.reg_sz, self.core_sz = G, edge, reg, core
        self.edge_caches = {n: LRUCache(edge) for n in G.nodes()}
        cent = nx.betweenness_centrality(G)
        reg_nodes = dict(sorted(cent.items(), key=lambda x: x[1], reverse=True)[:3])
        self.reg_caches = {n: LRUCache(reg) for n in reg_nodes}
        self.core_cache = LRUCache(core)
        self.demand_hist, self.adapt_int, self.min_sz, self.max_sz = {}, 100, 5, 500

    def adaptive_sizing(self, step, traffic):
        if step % self.adapt_int == 0:
            hour = dt.datetime.now().hour
            if hour not in self.demand_hist: self.demand_hist[hour] = []
            self.demand_hist[hour].append(traffic)
            for h in list(self.demand_hist.keys()):
                if len(self.demand_hist[h]) > 10: self.demand_hist[h] = self.demand_hist[h][-10:]
            if hour in self.demand_hist and self.demand_hist[hour]:
                avg_d = np.mean(self.demand_hist[hour])
                fact = min(5.0, max(0.3, avg_d / 100))
                new_edge = max(self.min_sz, min(self.max_sz, int(self.edge_sz * fact)))
                new_reg = max(self.min_sz + 5, min(self.max_sz, int(self.reg_sz * (1 + (fact - 1) * 0.7))))
                new_core = max(self.min_sz + 10, min(self.max_sz, int(self.core_sz * (1 + (fact - 1) * 0.3))))
                for c in self.edge_caches.values():
                    c.cap = new_edge
                    while len(c.cache) > c.cap: c.cache.popitem(last=False)
                for c in self.reg_caches.values():
                    c.cap = new_reg
                    while len(c.cache) > c.cap: c.cache.popitem(last=False)
                self.core_cache.cap = new_core
                while len(self.core_cache.cache) > self.core_cache.cap: self.core_cache.cache.popitem(last=False)
                print(f"Adapted: Edge={new_edge}, Reg={new_reg}, Core={new_core}")

    def access(self, content, req):
        if self.edge_caches[req].access(content): return "edge", True
        for rn, cache in self.reg_caches.items():
            if cache.access(content):
                self.edge_caches[req].insert(content);
                return "regional", True
        if self.core_cache.access(content):
            closest = self._find_closest_regional(req)
            if closest: self.reg_caches[closest].insert(content)
            self.edge_caches[req].insert(content);
            return "core", True
        return "origin", False

    def _find_closest_regional(self, req):
        try:
            dists = {}
            for rn in self.reg_caches.keys():
                try:
                    if (req in self.G.nodes() and rn in self.G.nodes() and nx.has_path(self.G, req, rn)):
                        path = nx.shortest_path(self.G, req, rn, weight='weight')
                        dists[rn] = len(path)
                except:
                    continue
            return min(dists, key=dists.get) if dists else list(self.reg_caches.keys())[0] if self.reg_caches else None
        except:
            return list(self.reg_caches.keys())[0] if self.reg_caches else None

    def insert(self, content, loc="edge", node=None):
        if loc == "edge" and node:
            self.edge_caches[node].insert(content)
        elif loc == "regional" and node:
            self.reg_caches[node].insert(content)
        elif loc == "core":
            self.core_cache.insert(content)


class PowerManager:
    def __init__(self, G, traffic_thresh=50, idle_thresh=30):
        self.G, self.traffic_thresh, self.idle_thresh = G, traffic_thresh, idle_thresh
        self.cluster_states, self.idle_timers = {}, {}

    def detect_idle(self):
        idle = []
        for n in self.G.nodes():
            traffic = sum(self.G[n][nb].get('traffic', 0) for nb in self.G.neighbors(n))
            if traffic < self.traffic_thresh:
                if n not in self.idle_timers: self.idle_timers[n] = 0
                self.idle_timers[n] += 1
            else:
                self.idle_timers[n] = 0
            if self.idle_timers.get(n, 0) >= self.idle_thresh: idle.append(n)
        return idle

    def manage_power(self, idle_nodes):
        for n in idle_nodes:
            state = self.cluster_states.get(n, 'active')
            if state == 'active':
                self.enter_low_power(n);
                self.cluster_states[n] = 'low_power'
                print(f"🌱 {n} -> LOW-POWER")
            elif state == 'low_power' and self.idle_timers[n] >= 60:
                self.shutdown(n);
                self.cluster_states[n] = 'shutdown'
                print(f"💤 {n} -> SHUTDOWN")

    def enter_low_power(self, n):
        orig = DEV_PWR.get(self.G.nodes[n].get('type', 'switch'), 50)
        self.G.nodes[n]['power'] = orig * 0.2
        self.G.nodes[n]['carbon_intensity'] *= 0.3
        self.G.nodes[n]['perf_factor'] = 0.5

    def shutdown(self, n):
        self.G.nodes[n]['power'] = 0
        self.G.nodes[n]['carbon_intensity'] = 0
        self.G.nodes[n]['perf_factor'] = 0
        self.G.nodes[n]['status'] = 'offline'

    def wake_up(self, n):
        orig_pwr = DEV_PWR.get(self.G.nodes[n].get('type', 'switch'), 50)
        orig_carb = CARBON_DATA.get(self.G.nodes[n].get('energy_type', 'high'), 450)
        self.G.nodes[n]['power'] = orig_pwr
        self.G.nodes[n]['carbon_intensity'] = orig_carb
        self.G.nodes[n]['perf_factor'] = 1.0
        self.G.nodes[n]['status'] = 'active'
        self.cluster_states[n] = 'active';
        self.idle_timers[n] = 0
        print(f"🚀 {n} WOKE UP")

    def monitor_traffic(self):
        for n in list(self.G.nodes()):
            if self.cluster_states.get(n) in ['low_power', 'shutdown']:
                demand = sum(self.G[n][nb].get('traffic', 0) for nb in self.G.neighbors(n))
                if demand > self.traffic_thresh * 3: self.wake_up(n)


class RLRouter:
    def __init__(self, G):
        self.G, self.q_table, self.lr, self.df, self.er = G, {}, 0.1, 0.9, 0.2
        self.ed, self.min_er = 0.995, 0.01

    def get_state(self, req, step):
        hour = (step // 60) % 24
        carbons = [self.G.nodes[n].get('carbon_intensity', 450) for n in self.G.nodes()]
        avg_c = np.mean(carbons)
        c_level = min([50, 100, 200, 300, 450], key=lambda x: abs(x - avg_c))
        t_slot = min([0, 6, 12, 18, 24], key=lambda x: abs(x - hour))
        return (c_level, t_slot, req % 3)

    def select_server(self, req, step):
        state = self.get_state(req, step)
        if rd.random() < self.er:
            avail = [n for n in self.G.nodes() if n != req and self.G.nodes[n].get('status') != 'offline']
            return rd.choice(avail) if avail else req
        if state in self.q_table:
            q_vals = self.q_table[state]
            avail_acts = {s: q for s, q in q_vals.items() if
                          s in self.G.nodes() and self.G.nodes[s].get('status') != 'offline'}
            if avail_acts: return max(avail_acts, key=avail_acts.get)
        return self.fallback(req)

    def fallback(self, req):
        avail = [n for n in self.G.nodes() if n != req and self.G.nodes[n].get('status') != 'offline']
        if not avail: return req
        carb_servers = [(n, self.G.nodes[n].get('carbon_intensity', 450)) for n in avail]
        return min(carb_servers, key=lambda x: x[1])[0]

    def update(self, s, a, r, ns):
        if s not in self.q_table: self.q_table[s] = {}
        cq = self.q_table[s].get(a, 0)
        nmq = max(self.q_table.get(ns, {}).values(), default=0)
        nq = cq + self.lr * (r + self.df * nmq - cq)
        self.q_table[s][a] = nq
        self.er = max(self.min_er, self.er * self.ed)

    def calc_reward(self, carb_saved, lat, cache_hit):
        return carb_saved * 0.7 - lat * 0.2 + (20 if cache_hit else 0)


def assign_energy(G):
    for n in G.nodes():
        r = rd.random()
        if r < 0.6:
            G.nodes[n]['carbon_intensity'], G.nodes[n]['energy_type'] = CARBON_DATA["high"], "high"
        elif r < 0.8:
            G.nodes[n]['carbon_intensity'], G.nodes[n]['energy_type'] = CARBON_DATA["medium"], "medium"
        elif r < 0.9:
            G.nodes[n]['carbon_intensity'], G.nodes[n]['energy_type'] = CARBON_DATA["low"], "low"
        else:
            G.nodes[n]['carbon_intensity'], G.nodes[n]['energy_type'] = CARBON_DATA["solar"], "solar"


def update_time_carbon(G, step):
    hour = (step // 60) % 24
    for n in G.nodes():
        e_type = G.nodes[n].get('energy_type', 'high')
        if e_type == "solar":
            if 6 <= hour <= 18:
                solar_mult = max(0.3, np.sin((hour - 6) * np.pi / 12))
                G.nodes[n]['carbon_intensity'] = CARBON_DATA["solar"] * (1 - solar_mult * 0.8)
            else:
                G.nodes[n]['carbon_intensity'] = CARBON_DATA["high"]
        elif e_type == "low" and (hour <= 6 or hour >= 20):
            G.nodes[n]['carbon_intensity'] = CARBON_DATA["low"] * 0.7


def create_regions(G, pos, num_r=6):
    if not pos:
        nodes = list(G.nodes());
        rs = max(1, len(nodes) // num_r)
        return {f"r_{i}": nodes[i * rs:(i + 1) * rs if i < num_r - 1 else len(nodes)] for i in range(num_r)}
    coords = np.array([(pos[n][0], pos[n][1]) for n in G.nodes()])
    nodes_list = list(G.nodes())
    kmeans = KMeans(n_clusters=num_r, random_state=42, n_init=10)
    labels = kmeans.fit_predict(coords)
    regions = {}
    for i in range(num_r): regions[f"r_{i}"] = [nodes_list[j] for j in range(len(labels)) if labels[j] == i]
    return regions


def compute_greenest(G, regions):
    greenest, stats = {}, {}
    for rn, nodes in regions.items():
        if not nodes: continue
        candidates = []
        for n in nodes:
            if G.nodes[n].get('status') != 'offline':
                c = G.nodes[n].get('carbon_intensity', 450);
                candidates.append((n, c))
        if candidates:
            candidates.sort(key=lambda x: x[1])
            gs, cv = candidates[0];
            greenest[rn] = gs
            c_vals = [c for _, c in candidates]
            stats[rn] = {'greenest': gs, 'green_carb': cv, 'avg_carb': np.mean(c_vals), 'count': len(candidates)}
    return greenest, stats


def find_region(n, regions):
    for rn, nodes in regions.items():
        if n in nodes: return rn
    return None


def regional_routing(req, regions, greenest, G):
    req_r = find_region(req, regions)
    if not req_r: return req
    gs = greenest.get(req_r)
    if not gs or G.nodes[gs].get('status') == 'offline': return req
    return gs


def carbon_routing(G, req, regions=None, greenest=None, max_latency=20):
    if regions and greenest: return regional_routing(req, regions, greenest, G)
    lat_penalty = max(1, int(max_latency / 10))
    server_lats, avail_servers = {}, []
    for s in G.nodes():
        if s == req: continue
        if G.nodes[s].get('status') == 'offline': continue
        try:
            if nx.has_path(G, req, s):
                path = nx.shortest_path(G, req, s, weight='weight')
                lats = len(path) - 1;
                server_lats[s] = lats;
                avail_servers.append(s)
        except:
            continue
    if not avail_servers: return req if G.nodes[req].get('type') == 'server' else rd.choice(list(G.nodes()))
    min_lat = min(server_lats.values());
    max_allowed = min_lat + lat_penalty
    candidates = []
    for s in avail_servers:
        if server_lats[s] <= max_allowed:
            c = G.nodes[s].get('carbon_intensity', 450);
            candidates.append((s, c, server_lats[s]))
    if not candidates:
        max_allowed += 2
        for s in avail_servers:
            if server_lats[s] <= max_allowed:
                c = G.nodes[s].get('carbon_intensity', 450);
                candidates.append((s, c, server_lats[s]))
    if not candidates:
        for s in avail_servers: c = G.nodes[s].get('carbon_intensity', 450); candidates.append((s, c, server_lats[s]))
    candidates.sort(key=lambda x: (x[1], x[2]))
    return candidates[0][0] if candidates else avail_servers[0]


def load_network(net_choice):
    nets = {
        "allegiance": {"dot": "Allegiance_Telecom.dot", "edge": "Allegiance_Telecom2.txt",
                       "city": "Allegiance_Telecom3.txt", "origin": 7},
        "athome": {"dot": "At_Home_Network.dot", "edge": "At_Home_Network2.txt", "city": "At_Home_Network3.txt",
                   "origin": 15},
        "cais": {"dot": "CAIS_Internet.dot", "edge": "CAIS_Internet2.txt", "city": "CAIS_Internet3.txt", "origin": 4},
        "att": {"dot": "ATT.dot", "edge": "ATT2.txt", "city": "ATT3.txt", "origin": 10}
    }
    cfg = nets[net_choice];
    G = nx.Graph();
    pos = {}
    with open(cfg["dot"], 'r') as f:
        for line in f:
            if 'pos=' in line:
                m = re.match(r'(\d+)\s+\[pos="([\d\.]+),\s*([\d\.]+)"', line.strip())
                if m:
                    n = int(m.group(1));
                    x = float(m.group(2));
                    y = float(m.group(3));
                    pos[n] = (x, y);
                    G.add_node(n)
                    if rd.random() < 0.2:
                        G.nodes[n]['type'], G.nodes[n]['power'] = 'router', DEV_PWR['router']
                    elif rd.random() < 0.4:
                        G.nodes[n]['type'], G.nodes[n]['power'] = 'server', DEV_PWR['server']
                    else:
                        G.nodes[n]['type'], G.nodes[n]['power'] = 'switch', DEV_PWR['switch']
                    G.nodes[n]['status'], G.nodes[n]['perf_factor'] = 'active', 1.0
    with open(cfg["edge"], 'r') as f:
        for line in f:
            parts = line.strip().split(',')
            if len(parts) >= 3:
                cap = float(parts[0]);
                u = int(parts[1]);
                v = int(parts[2])
                if u in G.nodes() and v in G.nodes(): G.add_edge(u, v, weight=cap, base_weight=cap)
    city_names = {}
    with open(cfg["city"], 'r') as f:
        for line in f:
            parts = line.strip().split(',', 1)
            if len(parts) == 2: city_names[int(parts[0])] = parts[1].strip('"')
    return G, pos, city_names, cfg["origin"]


def calc_energy(G, path, dur=2.0):
    t_hr = dur / 3600
    static = 0
    for n in path:
        if G.nodes[n].get('status') != 'offline':
            pwr = G.nodes[n].get('power', DEV_PWR.get(G.nodes[n].get("type", "switch"), 50))
            static += pwr * t_hr
    dynamic = 0
    for u, v in zip(path, path[1:]):
        if (G.nodes[u].get('status') != 'offline' and G.nodes[v].get('status') != 'offline'):
            dynamic += G[u][v].get("traffic", 10) * LINK_PWR * t_hr
    return static + dynamic


def zipf_dist(num_c, skew=1.6, num_req=2000, win=500, shift_freq=5):
    ranks = np.arange(1, num_c + 1);
    reqs = [];
    shifts = []
    weights = 1 / np.power(ranks, skew);
    weights /= weights.sum()
    for i in range(num_req):
        if i % (win / shift_freq) == 0:
            pop_c = np.random.choice(num_c, size=rd.randint(2, 5), replace=False)
            shift_mag = rd.uniform(2, 5)
            new_w = weights.copy();
            new_w[pop_c] *= shift_mag;
            new_w /= new_w.sum()
            weights = new_w;
            shifts.append((i, pop_c))
        reqs.append(np.random.choice(num_c, p=weights))
    return np.array(reqs), shifts


def predict_next(reqs, win=100, top=5, method="frequency"):
    win = reqs[-win:]
    if method == "frequency":
        freq = Counter(win);
        return [c for c, _ in freq.most_common(top)]
    elif method == "markov":
        if len(win) > 1:
            trans = {}
            for i in range(len(win) - 1):
                cur, nxt = win[i], win[i + 1]
                if cur not in trans: trans[cur] = Counter()
                trans[cur][nxt] += 1
            last = win[-1]
            if last in trans: return [i for i, _ in trans[last].most_common(top)]
        freq = Counter(win);
        return [c for c, _ in freq.most_common(top)]


def calc_emissions(energy): return (energy / 1000) * EMIT_FACTOR


def calc_cost(energy): return (energy / 1000) * ELEC_RATE


def predictive_caching(G, content_req, cache_sz=5, origin=0, pred_win=100, scenario="normal", regions=None,
                       greenest=None, use_rl=False, rl_agent=None):
    caches = {n: LRUCache(cache_sz) for n in G.nodes()}
    energy = lat = hits = misses = 0;
    pm = PowerManager(G)
    pred_method = "markov" if scenario == "special" else "frequency"
    for step, content in enumerate(content_req):
        req_node = rd.choice(list(G.nodes()))
        if use_rl and rl_agent:
            cur_state = rl_agent.get_state(req_node, step)
            req = rl_agent.select_server(req_node, step)
        else:
            req = carbon_routing(G, req_node, regions, greenest)
        if step % 100 == 0: update_network_congestion(G, step, G.graph.get('congestion_factor', 0.5))
        if step % 50 == 0:
            idle = pm.detect_idle();
            pm.manage_power(idle);
            pm.monitor_traffic()
        if step >= pred_win:
            pred = predict_next(content_req[:step], pred_win, cache_sz // 2, pred_method)
            for p in pred:
                if not caches[req].access(p): caches[req].insert(p)
        if caches[req].access(content):
            hits += 1
            if use_rl and rl_agent:
                carb_saved = 10;
                rew = rl_agent.calc_reward(carb_saved, 0, True)
                next_s = rl_agent.get_state(req_node, step + 1);
                rl_agent.update(cur_state, req, rew, next_s)
        else:
            misses += 1
            try:
                path = nx.shortest_path(G, req, origin, weight='weight')
                e = calc_energy(G, path, 2.0);
                energy += e;
                l = len(path) - 1;
                lat += l
                caches[req].insert(content)
                if use_rl and rl_agent:
                    carb_emit = calc_emissions(e);
                    base_carb = 50;
                    carb_saved = base_carb - carb_emit
                    rew = rl_agent.calc_reward(carb_saved, l, False)
                    next_s = rl_agent.get_state(req_node, step + 1);
                    rl_agent.update(cur_state, req, rew, next_s)
            except:
                misses += 1
    emissions = calc_emissions(energy);
    cost = calc_cost(energy)
    return energy, lat, hits, misses, emissions, cost


def cooperative_caching(G, content_req, cache_sz=5, origin=0, scenario="normal", regions=None, greenest=None,
                        use_rl=False, rl_agent=None):
    caches = {n: LRUCache(cache_sz) for n in G.nodes()}
    energy = lat = hits = misses = 0;
    pm = PowerManager(G)
    for step, content in enumerate(content_req):
        req_node = rd.choice(list(G.nodes()))
        if use_rl and rl_agent:
            cur_state = rl_agent.get_state(req_node, step)
            req = rl_agent.select_server(req_node, step)
        else:
            req = carbon_routing(G, req_node, regions, greenest)
        if step % 100 == 0: update_network_congestion(G, step, G.graph.get('congestion_factor', 0.5))
        if step % 50 == 0:
            idle = pm.detect_idle();
            pm.manage_power(idle);
            pm.monitor_traffic()
        found = False
        if caches[req].access(content):
            hits += 1; found = True
        else:
            check_n = True
            if scenario == "high" and rd.random() < 0.3: check_n = False
            if check_n:
                for nb in G.neighbors(req):
                    if caches[nb].access(content): hits += 1; found = True; break
        if not found:
            misses += 1
            try:
                path = nx.shortest_path(G, req, origin, weight='weight')
                e = calc_energy(G, path, 2.0);
                energy += e;
                lat += len(path) - 1
                caches[req].insert(content)
                if use_rl and rl_agent:
                    carb_emit = calc_emissions(e);
                    base_carb = 50;
                    carb_saved = base_carb - carb_emit
                    rew = rl_agent.calc_reward(carb_saved, len(path) - 1, False)
                    next_s = rl_agent.get_state(req_node, step + 1);
                    rl_agent.update(cur_state, req, rew, next_s)
            except:
                misses += 1
    emissions = calc_emissions(energy);
    cost = calc_cost(energy)
    return energy, lat, hits, misses, emissions, cost


def hierarchical_caching(G, content_req, cache_sz=5, origin=0, scenario="normal", regions=None, greenest=None,
                         use_rl=False, rl_agent=None):
    cs = HierarchicalCache(G, max(15, cache_sz // 3), max(25, cache_sz // 2), max(20, cache_sz // 4))
    energy = lat = hits = misses = 0;
    hier_hits = {"edge": 0, "regional": 0, "core": 0, "origin": 0};
    pm = PowerManager(G)
    for step, content in enumerate(content_req):
        req_node = rd.choice(list(G.nodes()))
        if use_rl and rl_agent:
            cur_state = rl_agent.get_state(req_node, step)
            req = rl_agent.select_server(req_node, step)
        else:
            req = carbon_routing(G, req_node, regions, greenest)
        if step % 100 == 0: update_network_congestion(G, step, G.graph.get('congestion_factor', 0.5))
        if step % 50 == 0:
            idle = pm.detect_idle();
            pm.manage_power(idle);
            pm.monitor_traffic()
        avg_traf = np.mean([G[u][v].get('traffic', 10) for u, v in G.edges()])
        cs.adaptive_sizing(step, avg_traf)
        level, found = cs.access(content, req)
        if found:
            hits += 1; hier_hits[level] += 1
        else:
            misses += 1
            try:
                path = nx.shortest_path(G, req, origin, weight='weight')
                e = calc_energy(G, path, 2.0);
                energy += e;
                lat += len(path) - 1
                if len(path) <= 3:
                    cs.insert(content, "edge", req)
                elif len(path) <= 6:
                    rn = cs._find_closest_regional(req)
                    if rn: cs.insert(content, "regional", rn)
                else:
                    cs.insert(content, "core")
                if use_rl and rl_agent:
                    carb_emit = calc_emissions(e);
                    base_carb = 50;
                    carb_saved = base_carb - carb_emit
                    rew = rl_agent.calc_reward(carb_saved, len(path) - 1, False)
                    next_s = rl_agent.get_state(req_node, step + 1);
                    rl_agent.update(cur_state, req, rew, next_s)
            except:
                misses += 1
    print(f"Hierarchy: {hier_hits}");
    emissions = calc_emissions(energy);
    cost = calc_cost(energy)
    return energy, lat, hits, misses, emissions, cost


def update_network_congestion(G, step, cong_fact=0.5):
    update_time_carbon(G, step)
    for u, v in G.edges():
        if 'base_weight' not in G[u][v]: G[u][v]['base_weight'] = G[u][v]['weight']
        cong = cong_fact * (1 + 0.3 * np.sin(step * 0.05) + 0.4 * rd.random())
        G[u][v]['weight'] = G[u][v]['base_weight'] * (1 + cong)
        if 'traffic_range' in G.graph:
            min_t, max_t = G.graph['traffic_range'];
            G[u][v]['traffic'] = rd.uniform(min_t, max_t)
        else:
            G[u][v]['traffic'] = rd.uniform(10, 100)


def simulate_network(G, strat, content_req, cache_sz=5, origin=0, scenario="normal", regions=None, greenest=None,
                     use_rl=False, rl_algo="rl"):
    rl_agent = RLRouter(G) if use_rl else None
    if strat == "Predictive":
        return predictive_caching(G, content_req, cache_sz, origin, 100, scenario, regions, greenest, use_rl, rl_agent)
    elif strat == "Cooperative":
        return cooperative_caching(G, content_req, cache_sz, origin, scenario, regions, greenest, use_rl, rl_agent)
    elif strat == "Hierarchical":
        return hierarchical_caching(G, content_req, cache_sz, origin, scenario, regions, greenest, use_rl, rl_agent)


# ==================== GRAPH FUNCTIONS ====================
def plot_results(net_name, scenario, e_res, h_res, em_res, c_res):
    strats = list(e_res.keys())
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
    colors = ['#4D4D4D', '#0072B2', '#2ECC71', '#E74C3C']

    # Energy
    bars = ax1.bar(range(len(strats)), [e_res[s] for s in strats], color=colors[:len(strats)], width=0.8)
    ax1.set_xticks(range(len(strats)));
    ax1.set_xticklabels(strats, rotation=15)
    ax1.set_title("Energy (Wh)", fontsize=14, fontweight='bold');
    ax1.set_ylabel("Energy (Wh)")

    # Hit Ratio
    bars = ax2.bar(range(len(strats)), [h_res[s] for s in strats], color=colors[:len(strats)], width=0.8)
    ax2.set_xticks(range(len(strats)));
    ax2.set_xticklabels(strats, rotation=15)
    ax2.set_title("Hit Ratio (%)", fontsize=14, fontweight='bold');
    ax2.set_ylabel("Hit Ratio (%)")

    # Emissions
    bars = ax3.bar(range(len(strats)), [em_res[s] for s in strats], color=colors[:len(strats)], width=0.8)
    ax3.set_xticks(range(len(strats)));
    ax3.set_xticklabels(strats, rotation=15)
    ax3.set_title("CO2 Emissions (kg)", fontsize=14, fontweight='bold');
    ax3.set_ylabel("CO2 (kg)")

    # Cost
    bars = ax4.bar(range(len(strats)), [c_res[s] for s in strats], color=colors[:len(strats)], width=0.8)
    ax4.set_xticks(range(len(strats)));
    ax4.set_xticklabels(strats, rotation=15)
    ax4.set_title("Cost (Yen)", fontsize=14, fontweight='bold');
    ax4.set_ylabel("Cost (Yen)")

    plt.suptitle(f"{net_name} - {scenario} Scenario", fontsize=16, fontweight='bold')
    plt.tight_layout();
    plt.savefig(f"results_{net_name}_{scenario}.png", dpi=300, bbox_inches='tight');
    plt.show()


def plot_comparison(net_name, all_res):
    scenarios = list(SCENARIOS.keys())
    strats = list(all_res[scenarios[0]]["energy"].keys())
    colors = {'Cooperative': '#4D4D4D', 'Predictive': '#0072B2', 'Hierarchical': '#2ECC71',
              'RL Hierarchical': '#E74C3C'}

    # Energy comparison
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))
    x_pos = np.arange(len(scenarios));
    width = 0.2

    for i, s in enumerate(strats):
        e_vals = [all_res[sc]["energy"][s] for sc in scenarios]
        ax1.bar(x_pos + i * width, e_vals, width, label=s, color=colors.get(s, '#999999'))
    ax1.set_xticks(x_pos + width * 1.5);
    ax1.set_xticklabels([s.replace('_', ' ').title() for s in scenarios])
    ax1.set_title("Energy Across Scenarios", fontsize=14, fontweight='bold');
    ax1.legend()

    # Hit ratio comparison
    for i, s in enumerate(strats):
        h_vals = [all_res[sc]["hit_ratio"][s] for sc in scenarios]
        ax2.bar(x_pos + i * width, h_vals, width, label=s, color=colors.get(s, '#999999'))
    ax2.set_xticks(x_pos + width * 1.5);
    ax2.set_xticklabels([s.replace('_', ' ').title() for s in scenarios])
    ax2.set_title("Hit Ratio Across Scenarios", fontsize=14, fontweight='bold');
    ax2.legend()

    # Emissions comparison
    for i, s in enumerate(strats):
        em_vals = [all_res[sc]["emissions"][s] for sc in scenarios]
        ax3.bar(x_pos + i * width, em_vals, width, label=s, color=colors.get(s, '#999999'))
    ax3.set_xticks(x_pos + width * 1.5);
    ax3.set_xticklabels([s.replace('_', ' ').title() for s in scenarios])
    ax3.set_title("Emissions Across Scenarios", fontsize=14, fontweight='bold');
    ax3.legend()

    # Cost comparison
    for i, s in enumerate(strats):
        c_vals = [all_res[sc]["cost"][s] for sc in scenarios]
        ax4.bar(x_pos + i * width, c_vals, width, label=s, color=colors.get(s, '#999999'))
    ax4.set_xticks(x_pos + width * 1.5);
    ax4.set_xticklabels([s.replace('_', ' ').title() for s in scenarios])
    ax4.set_title("Cost Across Scenarios", fontsize=14, fontweight='bold');
    ax4.legend()

    plt.suptitle(f"{net_name} - Strategy Comparison", fontsize=16, fontweight='bold')
    plt.tight_layout();
    plt.savefig(f"results_{net_name}_comparison.png", dpi=300, bbox_inches='tight');
    plt.show()


def plot_network(G, pos, cities, regions, greenest):
    plt.figure(figsize=(14, 12))
    region_colors = plt.cm.Set3(np.linspace(0, 1, len(regions)))

    for i, (rn, nodes) in enumerate(regions.items()):
        reg_color = region_colors[i % len(region_colors)]
        nx.draw_networkx_nodes(G, pos, nodelist=nodes, node_color=[reg_color], node_size=200, alpha=0.7)
        gs = greenest.get(rn)
        if gs and gs in nodes:
            nx.draw_networkx_nodes(G, pos, nodelist=[gs], node_color='red', node_size=500, edgecolors='black',
                                   linewidths=2)

    nx.draw_networkx_edges(G, pos, alpha=0.3);
    nx.draw_networkx_labels(G, pos, font_size=8)

    for rn, nodes in regions.items():
        if nodes:
            reg_pos = [pos[n] for n in nodes if n in pos]
            if reg_pos:
                cx = np.mean([p[0] for p in reg_pos]);
                cy = np.mean([p[1] for p in reg_pos])
                plt.text(cx, cy, rn, fontsize=12, fontweight='bold',
                         bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='red', label='Greenest Server'),
                       Patch(facecolor='lightgray', label='Other Servers')]
    plt.legend(handles=legend_elements, loc='upper right')
    plt.title("Regional Carbon-Aware Routing\n(Red = Greenest servers)", fontsize=14, fontweight='bold')
    plt.axis('off');
    plt.tight_layout();
    plt.show()


def plot_carbon_decision(G, req, chosen, pos, cities):
    plt.figure(figsize=(10, 8))
    node_colors = []
    color_map = {'high': 'red', 'medium': 'orange', 'low': 'yellow', 'solar': 'green'}
    for n in G.nodes():
        e_type = G.nodes[n].get('energy_type', 'high')
        node_colors.append(color_map.get(e_type, 'gray'))

    nx.draw(G, pos, with_labels=True, node_color=node_colors, node_size=300, font_size=8)
    nx.draw_networkx_nodes(G, pos, nodelist=[req], node_color='blue', node_size=500)
    nx.draw_networkx_nodes(G, pos, nodelist=[chosen], node_color='purple', node_size=500)

    try:
        path = nx.shortest_path(G, req, chosen, weight='weight')
        path_edges = list(zip(path, path[1:]))
        nx.draw_networkx_edges(G, pos, edgelist=path_edges, edge_color='red', width=3)
    except:
        pass

    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='blue', label='Requester'), Patch(facecolor='purple', label='Chosen Server'),
        Patch(facecolor='green', label='Solar'), Patch(facecolor='yellow', label='Low Carbon'),
        Patch(facecolor='orange', label='Medium Carbon'), Patch(facecolor='red', label='High Carbon')
    ]
    plt.legend(handles=legend_elements, loc='upper right')

    req_city = cities.get(req, f"Node {req}")
    chosen_city = cities.get(chosen, f"Node {chosen}")
    chosen_carb = G.nodes[chosen].get('carbon_intensity', 450)
    chosen_energy = G.nodes[chosen].get('energy_type', 'high')
    plt.title(f"Carbon-Aware Routing\n{req_city} → {chosen_city}\nCarbon: {chosen_carb}g/kWh ({chosen_energy})")
    plt.show()


def main():
    print("Network Caching Simulator with RL Routing")
    print("1. Allegiance 2. At Home 3. CAIS 4. AT&T")
    choice = input("Network (1-4): ").strip()
    net_map = {"1": "allegiance", "2": "athome", "3": "cais", "4": "att"}
    net_choice = net_map.get(choice, "allegiance")
    print("🤖 RL: 1.No 2.Yes");
    ai_choice = input("RL (1-2): ").strip()
    use_rl = ai_choice == "2"

    G, pos, cities, origin = load_network(net_choice)
    G.remove_nodes_from([n for n in G.nodes() if n not in pos])
    G.pos, G.cities = pos, cities;
    assign_energy(G)
    energy_counts = Counter([G.nodes[n].get('energy_type', 'high') for n in G.nodes()])
    print(f"Energy Dist: {dict(energy_counts)}")

    regions = create_regions(G, pos, 6)
    greenest, stats = compute_greenest(G, regions)
    print(f"Regions: {len(regions)}")
    for rn, s in stats.items():
        city = cities.get(s['greenest'], f"Node {s['greenest']}")
        print(f"  {rn}: {s['count']} servers, Greenest: {city} ({s['green_carb']}g)")

    # Show network visualization
    plot_network(G, pos, cities, regions, greenest)

    all_res = {}
    for scen, cfg in SCENARIOS.items():
        print(f"\n=== {scen} ===")
        G_s = G.copy();
        G_s.pos, G_s.cities = pos, cities
        G_s.graph['traffic_range'] = cfg['traffic'];
        G_s.graph['congestion_factor'] = 0.5
        content_req, _ = zipf_dist(cfg['contents'], cfg['zipf'], 500)

        strats = ["Cooperative", "Predictive", "Hierarchical"]
        if use_rl: strats.append("RL Hierarchical")

        e_res, l_res, h_res, em_res, c_res = {}, {}, {}, {}, {}
        for s in strats:
            use_rl_s = "RL" in s
            e, l, hits, misses, em, c = simulate_network(G_s, s.replace("RL ", ""), content_req, cfg['cache'], origin,
                                                         scen, regions, greenest, use_rl_s)
            hr = (hits / (hits + misses)) * 100 if (hits + misses) > 0 else 0
            e_res[s], l_res[s], h_res[s], em_res[s], c_res[s] = e, l, hr, em, c
            print(f"{s}: HR={hr:.1f}%, E={e:.1f}Wh, CO2={em:.3f}kg")

        all_res[scen] = {"energy": e_res, "latency": l_res, "hit_ratio": h_res, "emissions": em_res, "cost": c_res}

        # Show scenario results
        plot_results(net_choice, scen, e_res, h_res, em_res, c_res)

    # Show comparison across all scenarios
    plot_comparison(net_choice, all_res)

    print(f"\n=== RL Analysis ===")
    if use_rl: print("RL routing completed with adaptive learning!")


if __name__ == "__main__":
    main()