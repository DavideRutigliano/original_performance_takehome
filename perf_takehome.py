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
                for i in range(VLEN):
                    self.reads.add(self.slot[2] + i)
                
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
        self.scheduled = set()
        self.result = []
    
    def get_ready_instructions(self):
        ready = []
        for instr in self.instructions:
            if instr.id in self.scheduled:
                continue
            if all(dep.id in self.scheduled for dep in instr.dependencies):
                ready.append(instr)
        return ready
    
    def schedule(self):
        while len(self.scheduled) < len(self.instructions):
            ready = self.get_ready_instructions()
            if not ready:
                raise RuntimeError("Deadlock detected in scheduling")
            
            current_bundle = defaultdict(list)
            slots_used = defaultdict(int)
            
            def priority(instr):
                return SLOT_LIMITS.get(instr.engine, 1)
            
            ready_sorted = sorted(ready, key=priority)
            
            for instr in ready_sorted:
                engine = instr.engine
                if slots_used[engine] < SLOT_LIMITS.get(engine, 1):
                    current_bundle[engine].append(instr.slot)
                    slots_used[engine] += 1
                    self.scheduled.add(instr.id)
            
            if current_bundle:
                self.result.append(dict(current_bundle))
        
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

        tmp_idx_a, tmp_val_a, tmp_node_val_a, tmp_addr_vec_a = [self.alloc_scratch(n, VLEN) for n in ["tmp_idx_a", "tmp_val_a", "tmp_node_val_a", "tmp_addr_vec_a"]]
        tmp_idx_b, tmp_val_b, tmp_node_val_b, tmp_addr_vec_b = [self.alloc_scratch(n, VLEN) for n in ["tmp_idx_b", "tmp_val_b", "tmp_node_val_b", "tmp_addr_vec_b"]]
        
        hash_tmps_a = [[self.alloc_scratch(f'hash_tmp_{i}_s{j}_a', VLEN) for i in range(2)] for j in range(len(HASH_STAGES))]
        hash_tmps_b = [[self.alloc_scratch(f'hash_tmp_{i}_s{j}_b', VLEN) for i in range(2)] for j in range(len(HASH_STAGES))]

        branch_tmp1_a = self.alloc_scratch('branch_tmp1_a', VLEN)
        branch_tmp2_a = self.alloc_scratch('branch_tmp2_a', VLEN)
        branch_tmp3_a = self.alloc_scratch('branch_tmp3_a', VLEN)
        branch_tmp1_b = self.alloc_scratch('branch_tmp1_b', VLEN)
        branch_tmp2_b = self.alloc_scratch('branch_tmp2_b', VLEN)
        branch_tmp3_b = self.alloc_scratch('branch_tmp3_b', VLEN)

        forest_values_p_vec = self.alloc_scratch("forest_values_p_vec", VLEN)
        i_consts = [self.alloc_scratch(f'i_const_{i}', 1) for i in range(0, batch_size, VLEN)]
        num_batches = len(i_consts)

        tmp_addr_idx_lds = [self.alloc_scratch(f'tmp_addr_idx_ld_{i}') for i in range(num_batches)]
        tmp_addr_val_lds = [self.alloc_scratch(f'tmp_addr_val_ld_{i}') for i in range(num_batches)]

        # Initialization
        for i in range(len(init_vars)):
            self.add_pending("load", ("const", load_tmps[i], i))
        
        self.add_pending("load", ("const", zero_const, 0))
        self.add_pending("load", ("const", one_const, 1))
        
        for i, val in enumerate(c for item in HASH_STAGES for c in (item[1], item[4])):
            self.add_pending("load", ("const", hash_const_addrs[i], val))
        
        for i, val in enumerate(range(0, batch_size, VLEN)):
            self.add_pending("load", ("const", i_consts[i], val))

        for j in range(len(init_vars)):
            self.add_pending("load", ("load", self.scratch[init_vars[j]], load_tmps[j]))

        self.add_pending("valu", ("vbroadcast", zero_const_vec, zero_const))
        self.add_pending("valu", ("vbroadcast", one_const_vec, one_const))
        self.add_pending("valu", ("vbroadcast", n_nodes_vec, self.scratch["n_nodes"]))
        
        for i in range(len(HASH_STAGES)):
            self.add_pending("valu", ("vbroadcast", hash_const_vecs[i][0], hash_const_addrs[2*i]))
            self.add_pending("valu", ("vbroadcast", hash_const_vecs[i][1], hash_const_addrs[2*i+1]))
        
        self.add_pending("valu", ("vbroadcast", forest_values_p_vec, self.scratch["forest_values_p"]))
        
        if num_batches > 0:
            self.add_pending("alu", ("+", tmp_addr_idx_lds[0], self.scratch["inp_indices_p"], i_consts[0]))
            self.add_pending("alu", ("+", tmp_addr_val_lds[0], self.scratch["inp_values_p"], i_consts[0]))

        self._flush_pending()
        self.add("flow", ("pause",))

        # Main computation loop
        for r in range(rounds):
            if num_batches == 0:
                continue

            for i in range(1, num_batches):
                self.add_pending("alu", ("+", tmp_addr_idx_lds[i], self.scratch["inp_indices_p"], i_consts[i]))
                self.add_pending("alu", ("+", tmp_addr_val_lds[i], self.scratch["inp_values_p"], i_consts[i]))

            self.add_pending("load", ("vload", tmp_idx_a, tmp_addr_idx_lds[0]))
            self.add_pending("load", ("vload", tmp_val_a, tmp_addr_val_lds[0]))
            self.add_pending("valu", ("+", tmp_addr_vec_a, forest_values_p_vec, tmp_idx_a))
            
            for vi in range(VLEN):
                self.add_pending("load", ("load_offset", tmp_node_val_a, tmp_addr_vec_a, vi))

            for i_idx in range(num_batches):
                is_a = (i_idx % 2 == 0)
                curr_idx = tmp_idx_a if is_a else tmp_idx_b
                curr_val = tmp_val_a if is_a else tmp_val_b
                curr_node_val = tmp_node_val_a if is_a else tmp_node_val_b
                next_idx = tmp_idx_b if is_a else tmp_idx_a
                next_val = tmp_val_b if is_a else tmp_val_a
                next_addr_vec = tmp_addr_vec_b if is_a else tmp_addr_vec_a
                next_node_val = tmp_node_val_b if is_a else tmp_node_val_a
                hash_tmps = hash_tmps_a if is_a else hash_tmps_b
                branch_tmp1 = branch_tmp1_a if is_a else branch_tmp1_b
                branch_tmp2 = branch_tmp2_a if is_a else branch_tmp2_b
                branch_tmp3 = branch_tmp3_a if is_a else branch_tmp3_b

                self.add_pending("valu", ("^", curr_val, curr_val, curr_node_val))

                for i in range(len(HASH_STAGES)):
                    op1, _, op2, op3, _ = HASH_STAGES[i]
                    val1_vec, val3_vec = hash_const_vecs[i]
                    tmp1, tmp2 = hash_tmps[i]

                    self.add_pending("valu", (op1, tmp1, curr_val, val1_vec))
                    self.add_pending("valu", (op3, tmp2, curr_val, val3_vec))
                    
                    if i == 0 and i_idx + 1 < num_batches:
                        self.add_pending("load", ("vload", next_idx, tmp_addr_idx_lds[i_idx+1]))
                        self.add_pending("load", ("vload", next_val, tmp_addr_val_lds[i_idx+1]))
                    
                    self.add_pending("valu", (op2, curr_val, tmp1, tmp2))
                    
                    if i == 1 and i_idx + 1 < num_batches:
                        self.add_pending("valu", ("+", next_addr_vec, forest_values_p_vec, next_idx))
                    
                    if i > 1 and i_idx + 1 < num_batches:
                        load_offset = i - 2
                        if load_offset * 2 < VLEN:
                            self.add_pending("load", ("load_offset", next_node_val, next_addr_vec, load_offset * 2))
                            self.add_pending("load", ("load_offset", next_node_val, next_addr_vec, load_offset * 2 + 1))

                self.add_pending("valu", ("&", branch_tmp1, curr_val, one_const_vec))
                self.add_pending("valu", ("<<", branch_tmp2, curr_idx, one_const_vec))
                self.add_pending("valu", ("+", branch_tmp3, branch_tmp1, one_const_vec))
                self.add_pending("valu", ("+", curr_idx, branch_tmp2, branch_tmp3))
                self.add_pending("valu", ("<", branch_tmp1, curr_idx, n_nodes_vec))
                self.add_pending("flow", ("vselect", curr_idx, branch_tmp1, curr_idx, zero_const_vec))
                self.add_pending("store", ("vstore", tmp_addr_idx_lds[i_idx], curr_idx))
                self.add_pending("store", ("vstore", tmp_addr_val_lds[i_idx], curr_val))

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
        do_kernel_test(1, 2, 8, trace=True, prints=False)

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


if __name__ == "__main__":
    unittest.main()
