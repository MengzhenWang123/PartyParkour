"""Keep the original interrupted run separate from a checked replay of exactly the same schedule."""
import os

RETRY = os.environ.get('PHP_REPLAY_SAVE_CHECKED') == '1'
RUN = 'skill_recover_checked_11500' if RETRY else 'skill_recover_11500'
SAVE_EVERY = 50 if RETRY else 250
