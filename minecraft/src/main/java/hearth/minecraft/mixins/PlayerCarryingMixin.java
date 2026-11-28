package hearth.minecraft.mixins;

import hearth.minecraft.CarryPosture;
import hearth.minecraft.HearthMod;
import hearth.minecraft.HearthResident;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.server.network.ServerPlayerEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(PlayerEntity.class)
abstract class PlayerCarryingMixin {
    @Unique private final CarryPosture hearth$carryPosture = new CarryPosture();

    @Inject(method = "shouldDismount", at = @At("RETURN"), cancellable = true)
    private void hearth$pushDownFromArms(CallbackInfoReturnable<Boolean> result) {
        if ((Object) this instanceof ServerPlayerEntity player && player.getVehicle() instanceof HearthResident carrier
                && HearthMod.isLearner(player)) {
            boolean gettingDown = hearth$carryPosture.gettingDown(player.getWorld().getTime(), carrier.getId(),
                result.getReturnValueZ());
            result.setReturnValue(gettingDown);
            if (gettingDown) HearthMod.observeGettingDown(player, carrier);
        }
    }
}
