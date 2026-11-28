package hearth.minecraft;

import net.fabricmc.fabric.api.client.rendering.v1.EntityModelLayerRegistry;
import net.fabricmc.fabric.api.client.rendering.v1.EntityRendererRegistry;
import net.minecraft.client.model.Dilation;
import net.minecraft.client.model.ModelPart;
import net.minecraft.client.model.TexturedModelData;
import net.minecraft.client.render.entity.EntityRendererFactory;
import net.minecraft.client.render.entity.MobEntityRenderer;
import net.minecraft.client.render.entity.feature.HeldItemFeatureRenderer;
import net.minecraft.client.render.entity.model.BipedEntityModel;
import net.minecraft.client.render.entity.model.EntityModelLayer;
import net.minecraft.util.Arm;
import net.minecraft.util.Identifier;

/** Render the residents as Hearth's own humanoid cast. */
final class ResidentRenderer extends MobEntityRenderer<HearthResident, BipedEntityModel<HearthResident>> {
    private static final EntityModelLayer LAYER = new EntityModelLayer(Identifier.of("hearth", "resident"), "body");
    private static final Identifier MARA = texture("mara");
    private static final Identifier IONA = texture("iona");
    private static final Identifier NELL = texture("nell");
    private static final Identifier IDRIS = texture("idris");

    private static Identifier texture(String asset) {
        return Identifier.of("hearth", "textures/residents/" + asset + ".png");
    }

    static void register() {
        EntityModelLayerRegistry.registerModelLayer(LAYER,
            () -> TexturedModelData.of(BipedEntityModel.getModelData(Dilation.NONE, 0), 64, 64));
        EntityRendererRegistry.register(HearthResident.TYPE, ResidentRenderer::new);
    }

    private ResidentRenderer(EntityRendererFactory.Context context) {
        super(context, new ResidentModel(context.getPart(LAYER)), 0.45f);
        addFeature(new HeldItemFeatureRenderer<>(this, context.getHeldItemRenderer()));
    }

    private static final class ResidentModel extends BipedEntityModel<HearthResident> {
        ResidentModel(ModelPart root) {
            super(root);
        }

        @Override
        public void setAngles(HearthResident resident, float limbSwing, float limbSwingAmount, float age,
                              float headYaw, float headPitch) {
            super.setAngles(resident, limbSwing, limbSwingAmount, age, headYaw, headPitch);
            boolean right = resident.getMainArm() == Arm.RIGHT;
            ModelPart arm = right ? rightArm : leftArm;
            if (resident.isUsingItem()) {
                arm.pitch = -1.91f + head.pitch * 0.5f + 0.12f * (float)Math.sin(age * 0.7f);
                arm.yaw = right ? -0.22f : 0.22f;
                arm.roll = 0;
            } else if (resident.handRaised()) {
                arm.pitch = -1.45f;
                arm.yaw = 0;
                arm.roll = 0;
            }
        }
    }

    @Override
    public Identifier getTexture(HearthResident resident) {
        return switch (resident.getName().getString()) {
            case "Iona" -> IONA;
            case "Nell" -> NELL;
            case "Idris" -> IDRIS;
            default -> MARA;
        };
    }
}
