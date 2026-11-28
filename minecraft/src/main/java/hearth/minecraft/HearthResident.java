package hearth.minecraft;

import net.fabricmc.fabric.api.object.builder.v1.entity.FabricDefaultAttributeRegistry;
import net.minecraft.entity.EntityType;
import net.minecraft.entity.SpawnGroup;
import net.minecraft.entity.attribute.EntityAttributes;
import net.minecraft.entity.mob.MobEntity;
import net.minecraft.entity.mob.PathAwareEntity;
import net.minecraft.entity.ai.goal.LongDoorInteractGoal;
import net.minecraft.entity.ai.goal.SwimGoal;
import net.minecraft.entity.ai.pathing.MobNavigation;
import net.minecraft.inventory.SimpleInventory;
import net.minecraft.nbt.NbtCompound;
import net.minecraft.nbt.NbtElement;
import net.minecraft.registry.Registries;
import net.minecraft.registry.Registry;
import net.minecraft.util.Identifier;
import net.minecraft.world.World;

/** A resident has a Hearth body and inventory. Luna supplies its purposes. */
public final class HearthResident extends PathAwareEntity {
    public static final EntityType<HearthResident> TYPE = Registry.register(
        Registries.ENTITY_TYPE, Identifier.of("hearth", "resident"),
        EntityType.Builder.create(HearthResident::new, SpawnGroup.MISC)
            .dimensions(0.60f, 1.82f).eyeHeight(1.66f).build("hearth:resident")
    );

    private final SimpleInventory inventory = new SimpleInventory(8);
    private boolean canPaddle;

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
