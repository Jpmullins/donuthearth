package hearth.minecraft.mixins;

import hearth.minecraft.HearthMod;
import net.minecraft.entity.ItemEntity;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.server.network.ServerPlayerEntity;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.Unique;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfo;

@Mixin(ItemEntity.class)
abstract class WindfallPickupMixin {
    @Unique private String hearth$fruit;

    @Inject(method = "onPlayerCollision", at = @At("HEAD"))
    private void rememberFruit(PlayerEntity player, CallbackInfo callback) {
        ItemEntity item = (ItemEntity)(Object)this;
        hearth$fruit = player instanceof ServerPlayerEntity && item.getCommandTags().contains(HearthMod.WINDFALL)
            ? item.getStack().getName().getString() : null;
    }

    @Inject(method = "onPlayerCollision", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/entity/player/PlayerEntity;sendPickup(Lnet/minecraft/entity/Entity;I)V"))
    private void recordPickup(PlayerEntity player, CallbackInfo callback) {
        if (hearth$fruit != null && player instanceof ServerPlayerEntity serverPlayer) {
            HearthMod.observeWindfallPickup(serverPlayer, hearth$fruit);
        }
    }
}
