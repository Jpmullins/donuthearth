package hearth.minecraft;

/** A body that tires with effort and conditions through sustained, supported strides. */
final class Stamina {
    private static final double START = 42;
    private static final double LIMIT = 170;
    private double capacity = START;
    private double reserve = START;
    private double previousX;
    private double previousZ;
    private int strides;
    private boolean recovering;
    private long tick = Long.MIN_VALUE;

    void tick(double x, double z, boolean effort, boolean blocked, boolean supported, long time) {
        if (time == tick) return;
        tick = time;
        double pace = Math.hypot(x, z);
        double previousPace = Math.hypot(previousX, previousZ);
        boolean steady = supported && !blocked && pace > 0.065 && previousPace > 0.065
            && (previousX * x + previousZ * z) / (pace * previousPace) > 0.88;
        strides = steady ? strides + 1 : 0;
        if (strides >= 5 && effort) capacity = Math.min(LIMIT, capacity + 0.018);
        if (effort && !recovering) reserve = Math.max(0, reserve - (blocked ? 1.25 : 0.92));
        else reserve = Math.min(capacity, reserve + 0.42);
        if (reserve <= 0) recovering = true;
        if (recovering && reserve >= 0.3 * capacity) recovering = false;
        previousX = x;
        previousZ = z;
    }

    boolean canMove() { return !recovering; }
    double fatigue() { return Math.min(1, 1 - reserve / capacity); }
    double capacity() { return capacity; }
    int effortTicks() { return capacity < 85 ? 3 : capacity < 125 ? 4 : 5; }

    void restoreCapacity(double learnedCapacity) {
        if (!Double.isFinite(learnedCapacity)) return;
        capacity = Math.max(START, Math.min(LIMIT, learnedCapacity));
        reserve = capacity;
    }
}
