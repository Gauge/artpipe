from model_records import lock_rows


def weights(step, locks):
    return lock_rows("tools/artpipe/capabilities/audio2midi/install.lock.json")
