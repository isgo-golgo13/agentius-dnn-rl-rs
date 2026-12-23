# The two channels between a policy on the hot path and its observer.
#
# This is the wire contract behind `rl-telemetry`. Iteration 1 ships the
# schema as the record of intent and serves the same shapes as JSON over
# HTTP; code generation and the QUIC transport land with the first product
# integration.

@0xe1b7c4a9d2f38065;

struct Decision {
  policy  @0 :Text;
  version @1 :UInt32;
  step    @2 :UInt64;
  action  @3 :UInt32;
  reward  :union {
    unknown @4 :Void;
    value   @5 :Float32;
  }
}

struct KnobChange {
  union {
    explorationFloor @0 :Float32;
    rateCap          @1 :Float32;
  }
}

struct Knobs {
  explorationFloor @0 :Float32;
  rateCap          @1 :Float32;
}

struct Refusal {
  knob  @0 :Text;
  value @1 :Float32;
  min   @2 :Float32;
  max   @3 :Float32;
}

interface Observer {
  # Up: the policy reports what it did.
  report @0 (decisions :List(Decision));
}

interface Control {
  # Down: the observer asks for a change. The policy host applies it only
  # when the value is inside the knob's bounds.
  turn @0 (change :KnobChange) -> (result :TurnResult);
}

struct TurnResult {
  union {
    applied @0 :Knobs;
    refused @1 :Refusal;
  }
}
