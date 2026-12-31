# Where the offline synchronisers read later frames

The inputs of the models are past-only: nothing after the last frame of a window enters a feature (Phases 1 to 5, tested by changing every later frame). The choice of the event frame is a different step. Both synchronisers look at later frames to place it.

| Synchroniser | Source | Later frames that are read |
|---|---|---|
| Own, stage 1 | `step3_sync.py`, `constant_offset`, line 84 | One shift for a match half from the median event-to-ball distance of all its passes: the whole half |
| Own, stage 2, search | `refine_one`, line 99 | Every frame up to 2.5 s after the shifted event time |
| Own, stage 2, term b | `refine_one`, line 125 and 135 | The ball 0.4 s (10 frames) after the candidate frame must be further from the passer |
| Own, stage 2, term c | `refine_one`, line 142 | The ball speed 5 frames after the candidate minus 5 frames before |
| Own, positions | `common.py`, two-way 1 Hz Butterworth filter | Every position used in the search was smoothed forwards and backwards over the half |
| DataBallPy 0.8.1 | `utils/synchronise_tracking_and_event_data.py`, `_needleman_wunsch`, line 222 | All frames and events of a batch are aligned together |
| DataBallPy 0.8.1 | `get_player_ball_distance_increase_cost`, line 779 | Growth of the ball-to-passer distance from a central difference: one frame after the candidate |
| DataBallPy 0.8.1 | `pre_compute_synchronisation_variables`, line 387 | Ball acceleration from a centred Savitzky-Golay filter (default window 7): three later frames, plus the central differences |

The events themselves are the second later source: the passer, the event position and the fact that a pass happened are known only after the pass. This is acceptable for a study that looks back. A live system does not have the emitted frame, so an accuracy "0.4 s before the emitted frame" is not the accuracy of a live forecast.
