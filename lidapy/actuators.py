from lidapy.utils import get_logger
import inspect
import warnings

logger = get_logger(__name__)


class PolicyGenerator:
    ''' Gives every policy the same send() interface.

    ``send(args)`` calls the policy with ``*args`` (``dorsal_update, broadcast``)
    and returns its next command.
    A plain-function policy emits one command (its ``return`` value) and ends.
    A generator policy emits one command per ``yield`` and ends when it returns;
    after its first command, each ``yield`` receives the next cycle's ``args`` tuple.
    When a run ends, ``send()`` raises ``StopIteration`` (so ``MotorPlanExecution``
    drops the plan), and the next ``send()`` starts a fresh run. A run that ends
    without emitting any command raises a ``RuntimeWarning``.
    '''
    def __init__(self, func):
        self.func = func
        self.__name__ = getattr(func, "__name__", repr(func))
        self._run = None

    def _new_run(self):
        args = yield
        result = self.func(*args)
        if inspect.isgenerator(result):
            yield from result          # one command per yield; ends when the policy returns
        else:
            yield result               # a plain function's return is its one command

    def send(self, args):
        new_run = self._run is None    # first send, or the previous run ended
        if new_run:
            self._run = self._new_run()
            next(self._run)
        try:
            return self._run.send(args)
        except StopIteration:
            self._run = None
            if new_run:
                warnings.warn(f"Policy {self.__name__} ended without emitting a command", RuntimeWarning,
                              stacklevel=3)
            raise

class MotorPlan:
    '''
    A motor plan is a sequence of motor commands that can be executed by the motor system.
    Its policy is either a plain function, whose ``return`` is one command that
    ends the plan, or a generator that emits one command per ``yield`` and ends
    the plan when it returns (see :class:`PolicyGenerator`). It can be updated by the dorsal stream based
    on the current stimulus/agent state. The dorsal stream update is a function that takes
    the current state and changes the current motor command based on the current state and policy.

    The policy is always called as ``policy(dorsal_update, broadcast)``:
    the dorsal update supplies the sensory parameters (e.g. candidate targets) and
    the conscious broadcast, delivered to the sensory motor system by the Global
    Workspace, supplies what the plan is about (e.g. the cues that filter them).
    '''
    def __init__(self, name, policy):
        self.logger = get_logger(self.__class__.__name__)

        self.name = name
        self.policy = policy
        self.current_command = None

        self.policy_generator = PolicyGenerator(policy)
        self.logger.debug(f"Created motor plan {name} with policy {policy.__name__}")

    def __repr__(self) -> str:
        return f"MotorPlan(name={self.name}, policy={self.policy_generator.__name__})"
    
    def get_current_command(self):
        return self.current_command

    def emit_command(self, dorsal_update, broadcast=None):
        ''' Run the policy on the dorsal update and the conscious broadcast.

        Returns ``None`` when there is nothing to act on: both are empty.
        '''
        dorsal_update, broadcast = list(dorsal_update or []), list(broadcast or [])
        if not dorsal_update and not broadcast:
            self.current_command = None
            return None
        args = (dorsal_update, broadcast)
        self.current_command = self.policy_generator.send(args)
        if not isinstance(self.current_command, dict):
            raise TypeError(f"Motor plan {self.name} emitted command {self.current_command} which is not a dictionary. "
                             "Motor plans should emit a dictionary with actuator names as keys and its corresponding value(s).")
        self.logger.debug(f"Motor plan {self.name} emitted command {self.current_command}")
        return self.current_command
    