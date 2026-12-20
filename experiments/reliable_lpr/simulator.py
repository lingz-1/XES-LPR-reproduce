"""Batched frozen qDKT environment for the isolated resource protocol."""
import torch

class Simulator:
    def __init__(self, model, mapping, protocol, device="cuda"):
        self.model = model.eval().requires_grad_(False)
        self.device = torch.device(device)
        self.questions = tuple(protocol["practice"])
        self.kcs = tuple(sorted(protocol["probes"]))
        if not self.questions or not self.kcs or len(set(self.questions)) != len(self.questions):
            raise ValueError("empty or duplicate resources")
        probes = protocol["probes"]
        held = {q for qs in probes.values() for q in qs}
        if held & set(self.questions) or any(not qs or len(set(qs)) != len(qs) for qs in probes.values()):
            raise ValueError("invalid probe isolation")
        self.ki = {k:i for i,k in enumerate(self.kcs)}
        self.actions = torch.tensor([mapping[q] for q in self.questions], device=self.device)
        self.probe_ids = torch.tensor([mapping[q] for k in self.kcs for q in probes[k]], device=self.device)
        self.counts = torch.tensor([len(probes[k]) for k in self.kcs], device=self.device)
        self.dest = torch.repeat_interleave(torch.arange(len(self.kcs), device=self.device), self.counts)

    @torch.no_grad()
    def diagnose(self, state):
        head = self.model.head
        p = torch.nn.functional.linear(state[0][-1], head.weight[self.probe_ids], head.bias[self.probe_ids]).sigmoid()
        return torch.zeros((p.shape[0],len(self.kcs)),device=self.device,dtype=p.dtype).index_add_(1,self.dest,p)/self.counts

    @torch.no_grad()
    def step(self, state, action, uniforms):
        if action.ndim != 1 or action.dtype != torch.long or action.numel() != state[0].shape[1]:
            raise ValueError("invalid action batch")
        if (action < 0).any() or (action >= len(self.questions)).any():
            raise ValueError("illegal action")
        if uniforms.shape != action.shape or not torch.isfinite(uniforms).all() or (uniforms < 0).any() or (uniforms >= 1).any():
            raise ValueError("invalid uniforms")
        q = self.actions[action]
        p = self.model.score(state[0][-1], q).sigmoid()
        y = (uniforms < p).long()
        new = self.model.update(q[:,None], y[:,None], state)
        return new, self.diagnose(new), y

    @torch.no_grad()
    def prepare(self, tasks, mapping, eligible, min_targets=1):
        """Recompute initial diagnoses; never reuse the old all-item mastery audit."""
        rows = []
        excluded = {"missing_target":0,"all_mastered":0}
        for task in tasks:
            # Keep original target sets intact; do not silently drop unsupported targets.
            if len(task.targets) < min_targets or any(k not in self.ki for k in task.targets):
                excluded["missing_target"] += 1
                continue
            q = torch.tensor([[mapping[x] if x in eligible else self.model.n_questions-1 for x in task.questions]],device=self.device)
            r = torch.tensor([task.responses],device=self.device)
            state = self.model.update(q,r)
            diag = self.diagnose(state)[0]
            goal = torch.zeros(len(self.kcs),device=self.device,dtype=torch.bool)
            goal[[self.ki[k] for k in task.targets]] = True
            if (diag[goal]>=.5).all():
                excluded["all_mastered"] += 1
                continue
            rows.append((task.task_id, task.student_id, state, diag, goal))
        return rows, excluded
