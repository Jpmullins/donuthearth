package hearth.minecraft.mixins;

import hearth.minecraft.HearthMod;
import net.minecraft.component.type.FoodComponent;
import net.minecraft.entity.player.PlayerEntity;
import net.minecraft.item.ItemStack;
import net.minecraft.server.network.ServerPlayerEntity;
import net.minecraft.world.World;
import org.spongepowered.asm.mixin.Mixin;
import org.spongepowered.asm.mixin.injection.At;
import org.spongepowered.asm.mixin.injection.Inject;
import org.spongepowered.asm.mixin.injection.callback.CallbackInfoReturnable;

@Mixin(PlayerEntity.class)
abstract class PlayerEatingMixin {
    @Inject(method = "eatFood", at = @At(value = "INVOKE",
        target = "Lnet/minecraft/entity/player/HungerManager;eat(Lnet/minecraft/component/type/FoodComponent;)V",
        shift = At.Shift.AFTER))
    private void recordMeal(World world, ItemStack food, FoodComponent component, CallbackInfoReturnable<ItemStack> result) {
        if ((Object) this instanceof ServerPlayerEntity player && player.isUsingItem() && player.getActiveItem() == food) {
            HearthMod.observeEating(player, food);
        }
    }
}
