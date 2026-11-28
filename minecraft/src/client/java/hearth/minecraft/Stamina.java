package hearth.minecraft;

/** A body that tires with effort and conditions through coordinated, supported steps. */
final class Stamina {
    private static final double START = 9;
    private static final double LIMIT = 170;
    private double capacity = START;
    private double reserve = START;
    private double stepX;
    private double stepZ;
    private int steps;
    private long lastStep = -100;
    private boolean recovering;
    private long tick = Long.MIN_VALUE;

    void tick(double x, double z, boolean effort, boolean blocked, boolean supported, long time) {
        if (time == tick) return;
        tick = time;
        double pace = Math.hypot(x, z);
        if (effort && supported && !blocked && pace > 0.047) {
            boolean coordinated = time - lastStep <= 12 && stepX * x + stepZ * z > 0.88 * Math.hypot(stepX, stepZ) * pace;
            steps = coordinated ? steps + 1 : 1;
            stepX = x;
            stepZ = z;
            lastStep = time;
            if (steps >= 4) capacity = Math.min(LIMIT, capacity + 0.028);
        } else if (effort || time - lastStep > 12) {
            steps = 0;
        }
        double load = capacity < 20 ? 2.2 : 1.05;
        if (effort && !recovering) reserve = Math.max(0, reserve - load * (blocked ? 1.2 : 1));
        else reserve = Math.min(capacity, reserve + (capacity < 20 ? 0.085 : 0.38));
        if (reserve <= 0) recovering = true;
        if (recovering && reserve >= (capacity < 20 ? 0.85 : 0.4) * capacity) recovering = false;
    }

    boolean canMove() { return !recovering; }
    boolean canJump() { return capacity >= 20; }
    double fatigue() { return Math.min(1, 1 - reserve / capacity); }
    double capacity() { return capacity; }
    int effortTicks() { return capacity < 20 ? 1 : capacity < 42 ? 2 : capacity < 85 ? 3 : capacity < 125 ? 4 : 5; }

    void restoreCapacity(double learnedCapacity) {
        if (!Double.isFinite(learnedCapacity)) return;
        capacity = Math.max(START, Math.min(LIMIT, learnedCapacity));
        reserve = capacity;
    }

    void restoreOlderCapacity(double learnedCapacity) {
        restoreCapacity(START + Math.max(0, learnedCapacity - 42));
    }
}
