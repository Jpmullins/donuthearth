package hearth.minecraft;

import net.fabricmc.fabric.api.object.builder.v1.entity.FabricDefaultAttributeRegistry;
import net.minecraft.component.type.FoodComponent;
import net.minecraft.entity.EntityType;
import net.minecraft.entity.SpawnGroup;
import net.minecraft.entity.attribute.EntityAttributes;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.entity.mob.PathAwareEntity;
import net.minecraft.entity.ai.goal.LongDoorInteractGoal;
import net.minecraft.entity.ai.goal.SwimGoal;
import net.minecraft.entity.ai.pathing.MobNavigation;
import net.minecraft.entity.data.DataTracker;
import net.minecraft.entity.data.TrackedData;
import net.minecraft.entity.data.TrackedDataHandlerRegistry;
import net.minecraft.inventory.SimpleInventory;
import net.minecraft.item.ItemStack;
import net.minecraft.nbt.NbtCompound;
import net.minecraft.nbt.NbtElement;
import net.minecraft.registry.Registries;
import net.minecraft.registry.Registry;
import net.minecraft.server.world.ServerWorld;
import net.minecraft.util.Identifier;
import net.minecraft.world.World;

/** A resident has a Hearth body and inventory. Luna supplies its purposes. */
public final class HearthResident extends PathAwareEntity {
    private static final TrackedData<Boolean> HAND_RAISED = DataTracker.registerData(HearthResident.class,
        TrackedDataHandlerRegistry.BOOLEAN);
    public static final EntityType<HearthResident> TYPE = Registry.register(
        Registries.ENTITY_TYPE, Identifier.of("hearth", "resident"),
        EntityType.Builder.create(HearthResident::new, SpawnGroup.MISC)
            .dimensions(0.60f, 1.82f).eyeHeight(1.66f).build("hearth:resident")
    );

    private final SimpleInventory inventory = new SimpleInventory(8);
    private boolean canPaddle;
    private long raisedAt;
    private long raisedUntil;

    HearthResident(EntityType<? extends HearthResident> type, World world) {
        super(type, world);
        setPersistent();
        ((MobNavigation)getNavigation()).setCanPathThroughDoors(true);
        getNavigation().setCanSwim(true);
        goalSelector.add(0, new LongDoorInteractGoal(this, true));
        goalSelector.add(0, new SwimGoal(this) {
            @Override
            public boolean canStart() {
                return canPaddle && super.canStart();
            }
        });
    }

    static void register() {
        FabricDefaultAttributeRegistry.register(TYPE, MobEntity.createMobAttributes()
            .add(EntityAttributes.GENERIC_MOVEMENT_SPEED, 0.48)
            .add(EntityAttributes.GENERIC_FOLLOW_RANGE, 48.0));
    }

    @Override
    protected void initDataTracker(DataTracker.Builder builder) {
        super.initDataTracker(builder);
        builder.add(HAND_RAISED, false);
    }

    public boolean handRaised() {
        return dataTracker.get(HAND_RAISED);
    }

    boolean showHeldObject(long until) {
        long tick = getWorld().getTime();
        if (!handRaised()) {
            raisedAt = tick;
            dataTracker.set(HAND_RAISED, true);
        }
        raisedUntil = Math.max(raisedUntil, until);
        return tick - raisedAt >= 10;
    }

    void lowerHand() {
        dataTracker.set(HAND_RAISED, false);
        raisedUntil = 0;
    }

    @Override
    public void tick() {
        super.tick();
        if (!getWorld().isClient && handRaised() && (getWorld().getTime() >= raisedUntil || getMainHandStack().isEmpty())) {
            lowerHand();
        }
    }

    @Override
    public ItemStack eatFood(World world, ItemStack stack, FoodComponent foodComponent) {
        String food = stack.getName().getString();
        var remainder = super.eatFood(world, stack, foodComponent);
        if (world instanceof ServerWorld server) HearthMod.observeResidentEating(server, this, food, foodComponent);
        return remainder;
    }

    public SimpleInventory getInventory() {
        return inventory;
    }

    void setCanPaddle(boolean canPaddle) {
        this.canPaddle = canPaddle;
    }

    @Override
    public void writeCustomDataToNbt(NbtCompound nbt) {
        super.writeCustomDataToNbt(nbt);
        nbt.put("HearthStock", inventory.toNbtList(getRegistryManager()));
    }

    @Override
    public void readCustomDataFromNbt(NbtCompound nbt) {
        super.readCustomDataFromNbt(nbt);
        inventory.readNbtList(nbt.getList("HearthStock", NbtElement.COMPOUND_TYPE), getRegistryManager());
    }
}
