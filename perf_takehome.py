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


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.scratch = {}
        self.scratch_debug = {}
        self.scratch_ptr = 0
        self.const_map = {}
        self.curr_parallel_instrs = defaultdict(list)

    def debug_info(self):
        return DebugInfo(scratch_map=self.scratch_debug)

    def build(self, slots: list[tuple[Engine, tuple]], vliw: bool = False):
        # if not vliw or not slots:
            # Simple slot packing that just uses one slot per instruction bundle
            instrs = []
            for engine, slot in slots:
                instrs.append({engine: [slot]})
            return instrs

        # instrs = []
        # current_instr = defaultdict(list)
        # for engine, slot in slots:
        #     if len(current_instr[engine]) >= SLOT_LIMITS[engine]:
        #         instrs.append(current_instr)
        #         current_instr = defaultdict(list)
        #     current_instr[engine].append(slot)
        # if current_instr:
        #     instrs.append(current_instr)
        # return instrs

    def add(self, engine, slot):
        self.instrs.append({engine: [slot]})

    def add_to_buffer(self, engine, slot):
        if len(self.curr_parallel_instrs[engine]) >= SLOT_LIMITS[engine]:
            self.flush_buffer()
        self.curr_parallel_instrs[engine].append(slot)

    def flush_buffer(self):
        if self.curr_parallel_instrs:
            self.instrs.append(self.curr_parallel_instrs)
            self.curr_parallel_instrs = defaultdict(list)

    def alloc_scratch(self, name=None, length=1):
        addr = self.scratch_ptr
        if name is not None:
            self.scratch[name] = addr
            self.scratch_debug[addr] = (name, length)
        self.scratch_ptr += length
        assert self.scratch_ptr <= SCRATCH_SIZE, "Out of scratch space"
        return addr

    def scratch_const(self, val, name=None):
        if val not in self.const_map:
            addr = self.alloc_scratch(name)
            self.add_to_buffer("load", ("const", addr, val))
            self.const_map[val] = addr
        return self.const_map[val]

    def build_hash(self, val_hash_addr, tmp1, tmp2, hash_const_vecs):
        slots = []
        for hi, (op1, _, op2, op3, _) in enumerate(HASH_STAGES):
            val1_vec, val3_vec = hash_const_vecs[hi]
            slots.append(("valu", (op1, tmp1, val_hash_addr, val1_vec)))
            slots.append(("valu", (op3, tmp2, val_hash_addr, val3_vec)))
            slots.append(("valu", (op2, val_hash_addr, tmp1, tmp2)))
        return slots

    def build_kernel(
        self, forest_height: int, n_nodes: int, batch_size: int, rounds: int
    ):
        # --- PREAMBLE: Scratch Allocation and Initialization ---
        init_vars = [ "rounds", "n_nodes", "batch_size", "forest_height", "forest_values_p", "inp_indices_p", "inp_values_p" ]
        for v in init_vars:
            self.alloc_scratch(v, 1)

        load_tmps = [self.alloc_scratch(f"load_tmp_{i}") for i in range(len(init_vars))]
        
        # --- Constants and Pre-computation ---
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

        # --- VLEN-wide Pipeline Registers and Temporaries ---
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

        # --- Initialization ---
        all_const_ops = ([("const", load_tmps[i], i) for i in range(len(init_vars))] +
                         [("const", zero_const, 0), ("const", one_const, 1)] +
                         [("const", hash_const_addrs[i], val) for i, val in enumerate(c for item in HASH_STAGES for c in (item[1], item[4]))] +
                         [("const", i_consts[i], val) for i, val in enumerate(range(0, batch_size, VLEN))])

        all_load_ops = [("load", self.scratch[init_vars[j]], load_tmps[j]) for j in range(len(init_vars))]
        
        all_load_and_const_ops = all_const_ops + all_load_ops
        for op_tuple in all_load_and_const_ops:
            self.add_to_buffer("load", op_tuple)
        self.flush_buffer()

        all_vbroadcast_ops = ([("vbroadcast", zero_const_vec, zero_const), 
                               ("vbroadcast", one_const_vec, one_const), 
                               ("vbroadcast", n_nodes_vec, self.scratch["n_nodes"])] +
                              [("vbroadcast", hash_const_vecs[i][0], hash_const_addrs[2*i]) for i in range(len(HASH_STAGES))] +
                              [("vbroadcast", hash_const_vecs[i][1], hash_const_addrs[2*i+1]) for i in range(len(HASH_STAGES))])
        
        for op_tuple in all_vbroadcast_ops:
            self.add_to_buffer("valu", op_tuple)

        self.add_to_buffer("valu", ("vbroadcast", forest_values_p_vec, self.scratch["forest_values_p"]))
        
        if num_batches > 0:
            self.add_to_buffer("alu", ("+", tmp_addr_idx_lds[0], self.scratch["inp_indices_p"], i_consts[0]))
            self.add_to_buffer("alu", ("+", tmp_addr_val_lds[0], self.scratch["inp_values_p"], i_consts[0]))

        self.flush_buffer()
        
        self.add("flow", ("pause",))

        for r in range(rounds):
            if num_batches == 0: continue

            all_addr_calcs = []
            for i in range(1, num_batches):
                all_addr_calcs.append(("+", tmp_addr_idx_lds[i], self.scratch["inp_indices_p"], i_consts[i]))
                all_addr_calcs.append(("+", tmp_addr_val_lds[i], self.scratch["inp_values_p"], i_consts[i]))

            for op_tuple in all_addr_calcs:
                self.add_to_buffer("alu", op_tuple)
            self.flush_buffer()

            self.add_to_buffer("load", ("vload", tmp_idx_a, tmp_addr_idx_lds[0]))
            self.add_to_buffer("load", ("vload", tmp_val_a, tmp_addr_val_lds[0]))
            self.flush_buffer()

            self.add_to_buffer("valu", ("+", tmp_addr_vec_a, forest_values_p_vec, tmp_idx_a))
            self.flush_buffer()

            for vi in range(0, VLEN, 2):
                self.add_to_buffer("load", ("load_offset", tmp_node_val_a, tmp_addr_vec_a, vi))
                self.add_to_buffer("load", ("load_offset", tmp_node_val_a, tmp_addr_vec_a, vi + 1))
                self.flush_buffer()

            for i_idx in range(num_batches):
                is_a = (i_idx % 2 == 0)
                curr_idx, curr_val, curr_node_val = (tmp_idx_a, tmp_val_a, tmp_node_val_a) if is_a else (tmp_idx_b, tmp_val_b, tmp_node_val_b)
                next_idx, next_val, next_addr_vec, next_node_val = (tmp_idx_b, tmp_val_b, tmp_addr_vec_b, tmp_node_val_b) if is_a else (tmp_idx_a, tmp_val_a, tmp_addr_vec_a, tmp_node_val_a)
                hash_tmps = hash_tmps_a if is_a else hash_tmps_b
                branch_tmp1, branch_tmp2, branch_tmp3 = (branch_tmp1_a, branch_tmp2_a, branch_tmp3_a) if is_a else (branch_tmp1_b, branch_tmp2_b, branch_tmp3_b)

                self.add_to_buffer("valu", ("^", curr_val, curr_val, curr_node_val))
                self.flush_buffer()

                for i in range(len(HASH_STAGES)):
                    op1, _, op2, op3, _ = HASH_STAGES[i]
                    val1_vec, val3_vec = hash_const_vecs[i]
                    tmp1, tmp2 = hash_tmps[i]

                    self.add_to_buffer("valu", (op1, tmp1, curr_val, val1_vec))
                    self.add_to_buffer("valu", (op3, tmp2, curr_val, val3_vec))
                    if i == 0 and i_idx + 1 < num_batches:
                        self.add_to_buffer("load", ("vload", next_idx, tmp_addr_idx_lds[i_idx+1]))
                        self.add_to_buffer("load", ("vload", next_val, tmp_addr_val_lds[i_idx+1]))
                    if i > 1 and i_idx + 1 < num_batches:
                        load_offset = i-2
                        if load_offset*2 < VLEN:
                            self.add_to_buffer("load", ("load_offset", next_node_val, next_addr_vec, load_offset*2))
                            self.add_to_buffer("load", ("load_offset", next_node_val, next_addr_vec, load_offset*2+1))
                    self.flush_buffer()
                    
                    self.add_to_buffer("valu", (op2, curr_val, tmp1, tmp2))
                    if i == 1 and i_idx + 1 < num_batches:
                        self.add_to_buffer("valu", ("+", next_addr_vec, forest_values_p_vec, next_idx))

                    self.flush_buffer()
                
                self.add_to_buffer("valu", ("&", branch_tmp1, curr_val, one_const_vec))
                self.add_to_buffer("valu", ("<<", branch_tmp2, curr_idx, one_const_vec))
                self.flush_buffer()

                self.add_to_buffer("valu", ("+", branch_tmp3, branch_tmp1, one_const_vec))
                self.flush_buffer()
                
                self.add_to_buffer("valu", ("+", curr_idx, branch_tmp2, branch_tmp3))
                self.flush_buffer()

                self.add_to_buffer("valu", ("<", branch_tmp1, curr_idx, n_nodes_vec))
                self.flush_buffer()

                self.add_to_buffer("flow", ("vselect", curr_idx, branch_tmp1, curr_idx, zero_const_vec))
                self.flush_buffer()

                self.add_to_buffer("store", ("vstore", tmp_addr_idx_lds[i_idx], curr_idx))
                self.add_to_buffer("store", ("vstore", tmp_addr_val_lds[i_idx], curr_val))
                self.flush_buffer()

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
    # print(kb.instrs)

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
        inp_indices_p = ref_mem[5]
        if prints:
            print(machine.mem[inp_indices_p : inp_indices_p + len(inp.indices)])
            print(ref_mem[inp_indices_p : inp_indices_p + len(inp.indices)])
        # Updating these in memory isn't required, but you can enable this check for debugging
        # assert machine.mem[inp_indices_p:inp_indices_p+len(inp.indices)] == ref_mem[inp_indices_p:inp_indices_p+len(inp.indices)]

    print("CYCLES: ", machine.cycle)
    print("Speedup over baseline: ", BASELINE / machine.cycle)
    return machine.cycle


class Tests(unittest.TestCase):
    def test_ref_kernels(self):
        """
        Test the reference kernels against each other
        """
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
        # Full-scale example for performance testing
        do_kernel_test(1, 2, 8, trace=True, prints=False)

    # Passing this test is not required for submission, see submission_tests.py for the actual correctness test
    # You can uncomment this if you think it might help you debug
    # def test_kernel_correctness(self):
    #     for batch in range(1, 3):
    #         for forest_height in range(3):
    #             do_kernel_test(
    #                 forest_height + 2, forest_height + 4, batch * 16 * VLEN * N_CORES
    #             )

    def test_kernel_cycles(self):
        do_kernel_test(10, 16, 256)


# To run all the tests:
#    python perf_takehome.py
# To run a specific test:
#    python perf_takehome.py Tests.test_kernel_cycles
# To view a hot-reloading trace of all the instructions:  **Recommended debug loop**
# NOTE: The trace hot-reloading only works in Chrome. In the worst case if things aren't working, drag trace.json onto https://ui.perfetto.dev/
#    python perf_takehome.py Tests.test_kernel_trace
# Then run `python watch_trace.py` in another tab, it'll open a browser tab, then click "Open Perfetto"
# You can then keep that open and re-run the test to see a new trace.

# To run the proper checks to see which thresholds you pass:
#    python tests/submission_tests.py

if __name__ == "__main__":
    unittest.main()
