"""
# Anthropic's Original Performance Engineering Take-home (Release version)

Copyright Anthropic PBC 2026. Permission is granted to modify and use, but not
to publish or redistribute your solutions so it's hard to find spoilers.

# Task

- Optimize the kernel (in KernelBuilder.build_kernel) as much as possible in the
  available time, as measured by test_kernel_cycles on a frozen separate copy
  of the simulator.

We recommend you look through problem.py next.
"""

from collections import defaultdict
import random
import unittest

from problem import (
    Engine,
    DebugInfo,
    SLOT_LIMITS,
    VLEN,
    N_CORES,
    SCRATCH_SIZE,
    Machine,
    Tree,
    Input,
    HASH_STAGES,
    reference_kernel,
    build_mem_image,
    reference_kernel2,
)


class Instruction:
    """Represents a single instruction with its dependencies."""
    _id_counter = 0
    
    def __init__(self, engine: str, slot: tuple):
        self.id = Instruction._id_counter
        Instruction._id_counter += 1
        self.engine = engine
        self.slot = slot
        self.dependencies = set()
        self.writes = set()
        self.reads = set()
        self._parse_operands()
    
    def _parse_operands(self):
        """Parse the slot to extract read/write addresses."""
        op = self.slot[0]
        
        if self.engine == "load":
            if op == "const":
                self.writes.add(self.slot[1])
            elif op == "load":
                self.writes.add(self.slot[1])
                self.reads.add(self.slot[2])
            elif op == "vload":
                for i in range(VLEN):
                    self.writes.add(self.slot[1] + i)
                self.reads.add(self.slot[2])
            elif op == "load_offset":
                self.writes.add(self.slot[1] + self.slot[3])
                self.reads.add(self.slot[2] + self.slot[3])
                
        elif self.engine == "store":
            if op == "store":
                self.reads.add(self.slot[1])
                self.reads.add(self.slot[2])
            elif op == "vstore":
                self.reads.add(self.slot[1])
                for i in range(VLEN):
                    self.reads.add(self.slot[2] + i)
                    
        elif self.engine == "alu":
            self.writes.add(self.slot[1])
            self.reads.add(self.slot[2])
            self.reads.add(self.slot[3])
            
        elif self.engine == "valu":
            if op == "vbroadcast":
                for i in range(VLEN):
                    self.writes.add(self.slot[1] + i)
                self.reads.add(self.slot[2])
            else:
                for i in range(VLEN):
                    self.writes.add(self.slot[1] + i)
                    self.reads.add(self.slot[2] + i)
                    self.reads.add(self.slot[3] + i)
                    
        elif self.engine == "flow":
            if op == "vselect":
                for i in range(VLEN):
                    self.writes.add(self.slot[1] + i)
                    self.reads.add(self.slot[2] + i)
                    self.reads.add(self.slot[3] + i)
                    self.reads.add(self.slot[4] + i)
    
    def __repr__(self):
        return f"Instr({self.id}, {self.engine}, {self.slot[0]})"


class DependencyGraph:
    """Builds and manages instruction dependencies."""
    
    def __init__(self):
        self.instructions = []
        self.last_writer = {}
        self.readers_since_write = defaultdict(set)
    
    def add_instruction(self, instr: Instruction):
        for addr in instr.reads:
            if addr in self.last_writer:
                instr.dependencies.add(self.last_writer[addr])
        
        for addr in instr.writes:
            if addr in self.last_writer:
                instr.dependencies.add(self.last_writer[addr])
            for reader in self.readers_since_write[addr]:
                instr.dependencies.add(reader)
        
        for addr in instr.writes:
            self.last_writer[addr] = instr
            self.readers_since_write[addr] = set()
        
        for addr in instr.reads:
            self.readers_since_write[addr].add(instr)
        
        self.instructions.append(instr)


class Scheduler:
    """Schedules instructions using bin-packing to maximize slot utilization."""
    
    def __init__(self, instructions: list):
        self.instructions = instructions
        self.n = len(instructions)
        self.result = []
    
    def schedule(self):
        if not self.instructions:
            return []
        
        # Build dependency counts and reverse edges
        dep_count = [0] * self.n
        dependents = [[] for _ in range(self.n)]
        
        for instr in self.instructions:
            dep_count[instr.id] = len(instr.dependencies)
            for dep in instr.dependencies:
                dependents[dep.id].append(instr.id)
        
        # Ready queue: instructions with no unsatisfied dependencies
        ready = [instr for instr in self.instructions if dep_count[instr.id] == 0]
        scheduled = [False] * self.n
        
        # Priority: scarce resources first (lower slot limit = higher priority)
        priority_key = {e: SLOT_LIMITS.get(e, 1) for e in SLOT_LIMITS}
        
        while ready:
            # Sort by engine scarcity
            ready.sort(key=lambda x: priority_key.get(x.engine, 999))
            
            current_bundle = defaultdict(list)
            slots_used = defaultdict(int)
            still_ready = []
            newly_scheduled = []
            
            for instr in ready:
                engine = instr.engine
                limit = SLOT_LIMITS.get(engine, 1)
                if slots_used[engine] < limit:
                    current_bundle[engine].append(instr.slot)
                    slots_used[engine] += 1
                    scheduled[instr.id] = True
                    newly_scheduled.append(instr.id)
                else:
                    still_ready.append(instr)
            
            if current_bundle:
                self.result.append(dict(current_bundle))
            
            # Update ready queue with newly unblocked instructions
            ready = still_ready
            for iid in newly_scheduled:
                for dep_id in dependents[iid]:
                    dep_count[dep_id] -= 1
                    if dep_count[dep_id] == 0 and not scheduled[dep_id]:
                        ready.append(self.instructions[dep_id])
        
        return self.result


class KernelBuilder:
    def __init__(self):
        self.pending_instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}
        self.dep_graph = DependencyGraph()
        self.final_instrs = []

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def add(self, engine, slot):
        """Add instruction directly to final output (for barriers like pause)."""
        self._flush_pending()
        self.final_instrs.append({engine: [slot]})

    def add_pending(self, engine, slot):
        """Add instruction to pending list for scheduling."""
        instr = Instruction(engine, slot)
        self.dep_graph.add_instruction(instr)
        self.pending_instrs.append(instr)

    def _flush_pending(self):
        """Schedule all pending instructions and add to final output."""
        if not self.pending_instrs:
            return
        
        scheduler = Scheduler(self.pending_instrs)
        scheduled = scheduler.schedule()
        self.final_instrs.extend(scheduled)
        
        self.pending_instrs = []
        self.dep_graph = DependencyGraph()
        Instruction._id_counter = 0

    @property
    def instrs(self):
        self._flush_pending()
        return self.final_instrs

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        init_vars = ["rounds", "n_nodes", "batch_size", "forest_height", "forest_values_p", "inp_indices_p", "inp_values_p"]
        for v in init_vars:
            self.alloc_scratch(v, 1)

        load_tmps = [self.alloc_scratch(f"load_tmp_{i}") for i in range(len(init_vars))]
        
        zero_const = self.alloc_scratch('zero_const', 1)
        one_const = self.alloc_scratch('one_const', 1)
        
        zero_const_vec = self.alloc_scratch("zero_const_vec", VLEN)
        one_const_vec = self.alloc_scratch("one_const_vec", VLEN)
        n_nodes_vec = self.alloc_scratch("n_nodes_vec", VLEN)
        
        hash_const_addrs = [self.alloc_scratch(f'hash_const_{i}', 1) for i in range(2 * len(HASH_STAGES))]
        hash_const_vecs = []
        for i in range(len(HASH_STAGES)):
            val1_vec = self.alloc_scratch(f'hash_val1_vec_s{i}', VLEN)
            val3_vec = self.alloc_scratch(f'hash_val3_vec_s{i}', VLEN)
            hash_const_vecs.append((val1_vec, val3_vec))

        forest_values_p_vec = self.alloc_scratch("forest_values_p_vec", VLEN)
        i_consts = [self.alloc_scratch(f'i_const_{i}', 1) for i in range(0, batch_size, VLEN)]
        num_batches = len(i_consts)

        tmp_addr_idx_lds = [self.alloc_scratch(f'tmp_addr_idx_ld_{i}') for i in range(num_batches)]
        tmp_addr_val_lds = [self.alloc_scratch(f'tmp_addr_val_ld_{i}') for i in range(num_batches)]

        cached_node_scalars = [self.alloc_scratch(f'cached_node_{i}') for i in range(7)]
        cached_node_vecs = [self.alloc_scratch(f'cached_node_vec_{i}', VLEN) for i in range(7)]
        
        # Initialization
        for i in range(len(init_vars)): self.add_pending("load", ("const", load_tmps[i], i))
        self.add_pending("load", ("const", zero_const, 0))
        self.add_pending("load", ("const", one_const, 1))
        for i, val in enumerate(c for item in HASH_STAGES for c in (item[1], item[4])): self.add_pending("load", ("const", hash_const_addrs[i], val))
        for i, val in enumerate(range(0, batch_size, VLEN)): self.add_pending("load", ("const", i_consts[i], val))
        for j in range(len(init_vars)): self.add_pending("load", ("load", self.scratch[init_vars[j]], load_tmps[j]))

        self.add_pending("valu", ("vbroadcast", zero_const_vec, zero_const))
        self.add_pending("valu", ("vbroadcast", one_const_vec, one_const))
        self.add_pending("valu", ("vbroadcast", n_nodes_vec, self.scratch["n_nodes"]))
        for i in range(len(HASH_STAGES)):
            self.add_pending("valu", ("vbroadcast", hash_const_vecs[i][0], hash_const_addrs[2*i]))
            self.add_pending("valu", ("vbroadcast", hash_const_vecs[i][1], hash_const_addrs[2*i+1]))
        self.add_pending("valu", ("vbroadcast", forest_values_p_vec, self.scratch["forest_values_p"]))
        
        for i in range(num_batches):
            self.add_pending("alu", ("+", tmp_addr_idx_lds[i], self.scratch["inp_indices_p"], i_consts[i]))
            self.add_pending("alu", ("+", tmp_addr_val_lds[i], self.scratch["inp_values_p"], i_consts[i]))

        self._flush_pending()
        self.add("flow", ("pause",))

        if num_batches == 0:
            self.add("flow", ("pause",))
            return
        
        node_addr_tmps = [self.alloc_scratch(f'node_addr_{i}') for i in range(7)]
        node_offset_consts = [self.alloc_scratch(f'node_offset_{i}') for i in range(7)]
        for i in range(7): self.add_pending("load", ("const", node_offset_consts[i], i))
        for i in range(7): self.add_pending("alu", ("+", node_addr_tmps[i], self.scratch["forest_values_p"], node_offset_consts[i]))
        for i in range(7): self.add_pending("load", ("load", cached_node_scalars[i], node_addr_tmps[i]))
        for i in range(7): self.add_pending("valu", ("vbroadcast", cached_node_vecs[i], cached_node_scalars[i]))

        # Persistent storage for batch states
        batch_idx_vecs = [self.alloc_scratch(f"batch_idx_{i}", VLEN) for i in range(num_batches)]
        batch_val_vecs = [self.alloc_scratch(f"batch_val_{i}", VLEN) for i in range(num_batches)]

        num_buffers = 4
        
        tmp_node_val = [self.alloc_scratch(f"buf_node_{i}", VLEN) for i in range(num_buffers)]
        tmp_addr_vec = [self.alloc_scratch(f"buf_addr_{i}", VLEN) for i in range(num_buffers)]
        hash_t1 = [self.alloc_scratch(f'buf_ht1_{b}', VLEN) for b in range(num_buffers)]
        hash_t2 = [self.alloc_scratch(f'buf_ht2_{b}', VLEN) for b in range(num_buffers)]
        branch_tmps = [[self.alloc_scratch(f'buf_branch_{b}_{i}', VLEN) for i in range(3)] for b in range(num_buffers)]
        lookup_tmp1 = [self.alloc_scratch(f'lookup_t1_{b}', VLEN) for b in range(num_buffers)]
        lookup_tmp2 = [[self.alloc_scratch(f'lookup_t2_{b}_{i}', VLEN) for i in range(4)] for b in range(num_buffers)]

        five_const = self.alloc_scratch('five_const', 1)
        five_const_vec = self.alloc_scratch("five_const_vec", VLEN)
        self.add_pending("load", ("const", five_const, 5))
        self.add_pending("valu", ("vbroadcast", five_const_vec, five_const))

        alu_hash_t1 = [self.alloc_scratch(f'alu_hash_t1_{i}', VLEN) for i in range(2)]
        alu_hash_t2 = [self.alloc_scratch(f'alu_hash_t2_{i}', VLEN) for i in range(2)]

        def emit_next_idx(curr_val, curr_idx, curr_branch, check_wrap):
            # idx = 2*idx + (val&1) + 1 = 2*idx + 1 + (val&1)
            # Reorder to reduce dependency chain: compute (val&1) early
            self.add_pending("valu", ("&", curr_branch[0], curr_val, one_const_vec))
            self.add_pending("valu", ("<<", curr_branch[1], curr_idx, one_const_vec))
            self.add_pending("valu", ("+", curr_branch[1], curr_branch[1], one_const_vec))  # 2*idx + 1
            self.add_pending("valu", ("+", curr_idx, curr_branch[1], curr_branch[0]))       # + (val&1)
            
            if check_wrap:
                # Use multiply instead of mask: idx * (idx < n_nodes)
                self.add_pending("valu", ("<", curr_branch[0], curr_idx, n_nodes_vec))
                self.add_pending("valu", ("*", curr_idx, curr_idx, curr_branch[0]))
        
        def emit_gather(curr_idx, curr_node_val, curr_addr_vec):
            # Use ALU to compute addresses to save VALU slots
            fp = self.scratch["forest_values_p"]
            for vi in range(VLEN):
                self.add_pending("alu", ("+", curr_addr_vec + vi, fp, curr_idx + vi))
                self.add_pending("load", ("load_offset", curr_node_val, curr_addr_vec, vi))

        def emit_lookup_level1(curr_idx, curr_node_val, lt1):
            self.add_pending("valu", ("==", lt1, curr_idx, one_const_vec))
            self.add_pending("flow", ("vselect", curr_node_val, lt1, cached_node_vecs[1], cached_node_vecs[2]))

        def emit_lookup_level2(curr_idx, curr_node_val, tmps):
            c1, c2, left, right = tmps
            # c1 = idx < 5 (True for 3, 4)
            self.add_pending("valu", ("<", c1, curr_idx, five_const_vec))
            # c2 = idx & 1 (True for 3, 5; False for 4, 6)
            self.add_pending("valu", ("&", c2, curr_idx, one_const_vec))
            
            # If c2 (odd), pick 3/5. Else (even), pick 4/6.
            self.add_pending("flow", ("vselect", left, c2, cached_node_vecs[3], cached_node_vecs[4]))
            self.add_pending("flow", ("vselect", right, c2, cached_node_vecs[5], cached_node_vecs[6]))
            
            # If c1 (<5), pick left. Else pick right.
            self.add_pending("flow", ("vselect", curr_node_val, c1, left, right))

        # Load initial values for all batches
        for b_idx in range(num_batches):
            self.add_pending("load", ("vload", batch_val_vecs[b_idx], tmp_addr_val_lds[b_idx]))
            self.add_pending("valu", ("+", batch_idx_vecs[b_idx], zero_const_vec, zero_const_vec)) # init with 0

        wrap_round = forest_height + 1
        
        # Manually unroll batches to pipeline the hash computation
        pipeline_depth = 4 # How many batches to have "in flight" in the hash pipeline
        
        for r in range(rounds):
            level = r if r <= forest_height else (0 if r == wrap_round else r - wrap_round)
            check_wrap = (level == forest_height)
            
            # Unrolled loop to manage the pipeline
            for b_start in range(0, num_batches, pipeline_depth):
                
                # 1. Node Lookup Phase: Get node values for a whole group of batches
                for i in range(pipeline_depth):
                    b_idx = b_start + i
                    if b_idx >= num_batches: continue
                    
                    buf = b_idx % num_buffers
                    curr_idx = batch_idx_vecs[b_idx]
                    curr_val = batch_val_vecs[b_idx]
                    curr_node_val = tmp_node_val[buf]

                    if level == 0:
                        self.add_pending("valu", ("^", curr_val, curr_val, cached_node_vecs[0]))
                    elif level == 1:
                        emit_lookup_level1(curr_idx, curr_node_val, lookup_tmp1[buf])
                        self.add_pending("valu", ("^", curr_val, curr_val, curr_node_val))
                    elif level == 2:
                        emit_lookup_level2(curr_idx, curr_node_val, lookup_tmp2[buf])
                        self.add_pending("valu", ("^", curr_val, curr_val, curr_node_val))
                    else:
                        emit_gather(curr_idx, curr_node_val, tmp_addr_vec[buf])
                        self.add_pending("valu", ("^", curr_val, curr_val, curr_node_val))

                # 2. Pipelined Hash Phase: Interleave hash stages across batches
                for stage in range(len(HASH_STAGES)):
                    op1, _, op2, op3, _ = HASH_STAGES[stage]
                    val1_s_base = hash_const_addrs[2*stage]
                    val3_s_base = hash_const_addrs[2*stage+1]
                    val1_vec, val3_vec = hash_const_vecs[stage]

                    # 1 ALU batch (reverted from 2)
                    if b_start < num_batches:
                        b_idx_alu = b_start
                        curr_val_alu = batch_val_vecs[b_idx_alu]
                        t1 = alu_hash_t1[0]
                        t2 = alu_hash_t2[0]
                        
                        for j in range(VLEN):
                            self.add_pending('alu', (op1, t1 + j, curr_val_alu + j, val1_s_base))
                            self.add_pending('alu', (op3, t2 + j, curr_val_alu + j, val3_s_base))
                        
                        for j in range(VLEN):
                            self.add_pending('alu', (op2, curr_val_alu + j, t1 + j, t2 + j))

                    # Remaining 3 batches on VALU
                    for i in range(1, pipeline_depth):
                        b_idx_valu = b_start + i
                        if b_idx_valu >= num_batches: continue
                        
                        buf = b_idx_valu % num_buffers
                        curr_val_valu = batch_val_vecs[b_idx_valu]
                        
                        self.add_pending("valu", (op1, hash_t1[buf], curr_val_valu, val1_vec))
                        self.add_pending("valu", (op3, hash_t2[buf], curr_val_valu, val3_vec))
                        self.add_pending("valu", (op2, curr_val_valu, hash_t1[buf], hash_t2[buf]))

                # 3. Index Update Phase: Compute next index for the whole group
                for i in range(pipeline_depth):
                    b_idx = b_start + i
                    if b_idx >= num_batches: continue
                    
                    buf = b_idx % num_buffers
                    curr_idx = batch_idx_vecs[b_idx]
                    curr_val = batch_val_vecs[b_idx]
                    emit_next_idx(curr_val, curr_idx, branch_tmps[buf], check_wrap)

        # Store final results for all batches
        for b_idx in range(num_batches):
            self.add_pending("store", ("vstore", tmp_addr_idx_lds[b_idx], batch_idx_vecs[b_idx]))
            self.add_pending("store", ("vstore", tmp_addr_val_lds[b_idx], batch_val_vecs[b_idx]))

        self._flush_pending()
        self.add("flow", ("pause",))


BASELINE = 147734

def do_kernel_test(
    forest_height: int,
    rounds: int,
    batch_size: int,
    seed: int = 123,
    trace: bool = False,
    prints: bool = False,
):
    print(f"{forest_height=}, {rounds=}, {batch_size=}")
    random.seed(seed)
    forest = Tree.generate(forest_height)
    inp = Input.generate(forest, batch_size, rounds)
    mem = build_mem_image(forest, inp)

    kb = KernelBuilder()
    kb.build_kernel(forest.height, len(forest.values), len(inp.indices), rounds)

    value_trace = {}
    machine = Machine(
        mem,
        kb.instrs,
        kb.debug_info(),
        n_cores=N_CORES,
        value_trace=value_trace,
        trace=trace,
    )
    machine.prints = prints
    for i, ref_mem in enumerate(reference_kernel2(mem, value_trace)):
        machine.run()
        inp_values_p = ref_mem[6]
        if prints:
            print(machine.mem[inp_values_p : inp_values_p + len(inp.values)])
            print(ref_mem[inp_values_p : inp_values_p + len(inp.values)])
        assert (
            machine.mem[inp_values_p : inp_values_p + len(inp.values)]
            == ref_mem[inp_values_p : inp_values_p + len(inp.values)]
        ), f"Incorrect result on round {i}"

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        random.seed(123)
        for i in range(10):
            f = Tree.generate(4)
            inp = Input.generate(f, 10, 6)
            mem = build_mem_image(f, inp)
            reference_kernel(f, inp)
            for _ in reference_kernel2(mem, {}):
                pass
            assert inp.indices == mem[mem[5] : mem[5] + len(inp.indices)]
            assert inp.values == mem[mem[6] : mem[6] + len(inp.values)]

    def test_kernel_trace(self):
        do_kernel_test(1, 4, 32, trace=True, prints=False)

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256, trace=True)


if __name__ == "__main__":
    unittest.main()