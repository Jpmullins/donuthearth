package hearth.minecraft;

/** Translate sustained crouching into the effort of getting down from someone's arms. */
public final class CarryPosture {
    private static final int GET_DOWN_TICKS = 12;
    private int carrier = -1;
    private long lastTick = -1;
    private long began = -1;

    public boolean gettingDown(long tick, int resident, boolean crouching) {
        if (resident != carrier || tick < lastTick || tick - lastTick > 1 || !crouching) began = -1;
        carrier = resident;
        lastTick = tick;
        if (!crouching) return false;
        if (began < 0) began = tick;
        return tick - began >= GET_DOWN_TICKS;
    }
}
